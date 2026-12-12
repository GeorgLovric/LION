# =============================================================================
# This file is part of LION library
# License : GPL-3
# =============================================================================
"""Batched CUDA integration of the Brownian and Néel MPI particle models."""

import math
import warnings

import numpy as np
import torch

from LION.operators.mpi.fokker_planck import (
    _degree_order,
    _sparse_csr,
    _sphere_quadrature,
    brownian_matrices,
    neel_matrices,
    real_spherical_harmonics,
)


def _cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The CUDA MPI models require an NVIDIA GPU and CUDA-enabled PyTorch"
        )
    return torch.device("cuda", torch.cuda.current_device())


def _periodic_field(field, subdivisions):
    """Fourier interpolation of a real trace, including the even-length Nyquist bin."""
    if subdivisions == 1:
        return field
    samples = field.shape[1]
    spectrum = torch.fft.rfft(field, dim=1, norm="forward")
    if samples % 2 == 0:
        spectrum[:, -1] *= 0.5
    return torch.fft.irfft(spectrum, n=samples * subdivisions, dim=1, norm="forward")


def brownian_fokker_planck_model_cuda(
    moment, beta, relaxation_time, period, max_degree, warmup_time=None
):
    """Build the batched GPU Brownian model with the reference RK4 step size."""
    device = _cuda_device()
    diffusion = 0.5 / relaxation_time
    if warmup_time is None:
        warmup_time = 10 * relaxation_time
    laplacian, drift, rows = brownian_matrices(max_degree)
    degrees, orders = np.array(_degree_order(max_degree)).T
    points, weights = _sphere_quadrature(max_degree + 3)
    projection = real_spherical_harmonics(max_degree, points) * weights
    points = torch.as_tensor(points, device=device)

    def operators(keep):
        matrices = drift[:, keep][:, :, keep].reshape(-1, keep.sum())
        return (
            torch.as_tensor(diffusion * laplacian[keep, None], device=device),
            _sparse_csr(diffusion * beta * matrices).to(device),
            torch.as_tensor(rows[:, keep], device=device),
            torch.as_tensor(projection[keep], device=device),
            int(np.count_nonzero(degrees[keep] < max_degree)),
        )

    full = operators(np.ones(degrees.size, dtype=bool))
    planar = operators((degrees + orders) % 2 == 0)

    @torch.no_grad()
    def model(B):
        if B.ndim != 3 or B.shape[-1] != 3 or B.shape[1] < 2 or B.is_complex():
            raise ValueError(
                "B must contain real fields of shape (voxels, samples >= 2, 3)"
            )
        fields = B.to(device=device, dtype=torch.float64)
        if not fields.isfinite().all():
            raise ValueError("B must be finite")
        if not fields.shape[0]:
            return fields.to(B.device)
        lap, sparse, observable, equilibrium, last = (
            planar if not fields[..., 2].any() else full
        )
        voxels, samples, _ = fields.shape
        radius = (
            1.2
            * diffusion
            * max_degree
            * math.hypot(max_degree + 1, beta * float(fields.norm(dim=-1).max()))
        )
        substeps = max(1, math.ceil(radius * period / (samples * 2.5)))
        steps = samples * substeps
        dt = period / steps
        warmup = math.ceil(warmup_time / dt)
        grid = _periodic_field(fields, 2 * substeps).permute(1, 2, 0)

        def rhs(state, field):
            drift_state = (sparse @ state).reshape(3, -1, voxels)
            return lap * state + (field[:, None] * drift_state).sum(0)

        exponent = beta * points @ grid[(-2 * warmup) % len(grid)]
        state = equilibrium @ (exponent - exponent.amax(0)).exp()
        state = state / (state[:1] * math.sqrt(4 * math.pi))
        out = torch.empty_like(fields)
        top = fields.new_zeros(())
        for i in range(-warmup, steps):
            if i >= 0 and i % substeps == 0:
                out[:, i // substeps] = (observable @ state).T
                top = torch.maximum(
                    top,
                    state[last:].square().sum(0).max() / state.square().sum(0).max(),
                )
            half = grid[(2 * i + 1) % len(grid)]
            k1 = rhs(state, grid[(2 * i) % len(grid)])
            k2 = rhs(state + (dt / 2) * k1, half)
            k3 = rhs(state + (dt / 2) * k2, half)
            k4 = rhs(state + dt * k3, grid[(2 * i + 2) % len(grid)])
            state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not out.isfinite().all():
            raise RuntimeError("CUDA Brownian RK4 integration diverged")
        if top > 0.01:
            warnings.warn("Increase fp_max_degree to resolve the Brownian density")
        return (moment * out).to(B.device)

    return model


def neel_fokker_planck_model_cuda(**kwargs):
    """Build the Néel model with batched, sparse implicit solves on the GPU."""
    return _neel_model(**kwargs, device=_cuda_device())


def _bicgstab(apply, rhs, initial, threshold):
    """Batched BiCGSTAB on columns, stopping on the true preconditioned residual."""
    x = initial
    residual = rhs - apply(x)
    shadow = residual
    direction = residual
    rho = (shadow * residual).sum(0)
    for iteration in range(128):
        active = residual.abs().amax(0) > threshold
        image = apply(direction)
        alpha = torch.where(active, rho / (shadow * image).sum(0), 0.0)
        half = residual - alpha * image
        image_half = apply(half)
        omega = torch.where(
            half.abs().amax(0) > threshold,
            (image_half * half).sum(0) / image_half.square().sum(0),
            0.0,
        )
        x = x + alpha * direction + omega * half
        residual = half - omega * image_half
        next_rho = (shadow * residual).sum(0)
        beta = torch.where(
            residual.abs().amax(0) > threshold, (next_rho / rho) * (alpha / omega), 0.0
        )
        direction = residual + beta * (direction - omega * image)
        rho = next_rho
        # Amortize the CUDA host synchronization across several iterations.
        if iteration % 4 == 3 and bool((residual.abs().amax(0) <= threshold).all()):
            if bool(((rhs - apply(x)).abs().amax(0) <= 2 * threshold).all()):
                return x
            break
    return None


def _neel_model(
    moment,
    beta,
    relaxation_time,
    period,
    max_degree,
    anisotropy,
    damping,
    easy_axis=(0.0, 0.0, 1.0),
    rtol=1e-5,
    atol=1e-8,
    tol=1e-6,
    max_periods=50,
    *,
    device,
):
    """Implicit BDF2 with a backward Euler start and periodic trace refinement."""
    offset, drift, rows = neel_matrices(max_degree, easy_axis, anisotropy, damping)
    blocks = np.concatenate((offset[None], drift))
    modes = offset.shape[0]
    operator = _sparse_csr(blocks.reshape(4 * modes, modes)).to(device)
    diagonal = torch.tensor(blocks.diagonal(axis1=1, axis2=2).copy(), device=device)
    points, weights = _sphere_quadrature(max_degree + 3)
    axis = np.asarray(easy_axis) / np.linalg.norm(easy_axis)
    barrier = torch.as_tensor(anisotropy * (points @ axis) ** 2, device=device)[:, None]
    projection = torch.as_tensor(
        real_spherical_harmonics(max_degree, points) * weights, device=device
    )
    points = torch.as_tensor(points, device=device)
    observable = torch.as_tensor(rows, device=device)
    top_start = max_degree**2

    def integrate(fields, initial, subdivisions):
        _, samples, _ = fields.shape
        drive = _periodic_field(fields, subdivisions).permute(1, 2, 0)
        steps = len(drive)
        dt = period / (steps * 2 * relaxation_time)
        state = initial
        older = None
        previous_trace = None
        for _ in range(max_periods):
            trace = []
            top = state.new_zeros(())
            for step in range(steps):
                if step % subdivisions == 0:
                    trace.append((observable @ state).T)
                    top = torch.maximum(
                        top, (state[top_start:].norm(dim=0) / state.norm(dim=0)).max()
                    )
                field = drive[(step + 1) % steps]
                h = dt if older is None else (2 / 3) * dt
                rhs = state if older is None else (4 * state - older) / 3
                inv_diag = (
                    1 - h * (diagonal[0, :, None] + diagonal[1:].T @ field)
                ).reciprocal()

                def apply(x):
                    terms = (operator @ x).reshape(4, modes, -1)
                    generator = terms[0] + (terms[1:] * field[:, None]).sum(0)
                    return inv_diag * (x - h * generator)

                new = _bicgstab(apply, inv_diag * rhs, state, atol * 0.01)
                if new is None:
                    return None
                older, state = state, new
            trace = torch.stack(trace, dim=1)
            if previous_trace is not None and bool(
                (trace - previous_trace).abs().max() < tol
            ):
                return trace, top, True
            previous_trace = trace
        return previous_trace, top, False

    @torch.no_grad()
    def model(B):
        if B.ndim != 3 or B.shape[-1] != 3 or B.shape[1] < 2 or B.is_complex():
            raise ValueError(
                "B must contain real fields of shape (voxels, samples >= 2, 3)"
            )
        fields = B.to(device=device, dtype=torch.float64) * beta
        if not fields.isfinite().all():
            raise ValueError("B must be finite")
        if not fields.shape[0]:
            return fields.to(B.device)
        exponent = points @ fields[:, 0].T + barrier
        initial = projection @ (exponent - exponent.amax(0)).exp()
        initial = initial / (math.sqrt(4 * math.pi) * initial[:1])
        previous = None
        for refinement in range(10):
            result = integrate(fields, initial, 2**refinement)
            if result is None:
                previous = None
                continue
            trace, top, periodic = result
            if previous is not None and torch.allclose(
                trace, previous, atol=atol, rtol=rtol
            ):
                if not periodic:
                    warnings.warn(
                        f"Néel magnetization did not reach periodicity in {max_periods} periods"
                    )
                if top > 0.1:
                    warnings.warn("Increase fp_max_degree to resolve the Néel density")
                return (moment * trace).to(B.device)
            previous = trace
        raise RuntimeError(
            "CUDA Néel BDF2 failed to converge under time-step refinement"
        )

    return model
