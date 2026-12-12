# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME
# =============================================================================
"""Fokker-Planck models of Brownian, Neel and coupled particle rotation.

The density ``f(m, t)`` of the moments' directions on the unit sphere follows
Brown's equation::

    2 tau df/dt = Lap f + div(f grad V) + (1/alpha) m . (grad V x grad f)
    V = -beta B . m - sigma (m . n)^2

and the mean moment of a particle is ``m_bar = m_0 * integral of m f``.

- Brownian rotation: the moments are fixed in the particles, which rotate
  in a fluid: ``tau = tau_B = 3 eta V_H / (k_B T)``, no anisotropy
  (``sigma = 0``) and no precession term. Its stationary solution,
  ``f ~ exp(beta B.m)``, gives the Langevin model.
- Neel rotation: the moments rotate inside fixed particles, against a
  uniaxial anisotropy along ``n`` (``sigma = K V_c / (k_B T)``), with Gilbert
  damping ``alpha`` and gyromagnetic ratio ``gamma``: ``tau = tau_N =
  m_0 (1 + alpha^2) / (2 gamma alpha k_B T)`` (MNPDynamics.jl's ``τNeel``).
  The precession term follows the standard LLG convention, dm/dt = -gamma m x
  B (as MNPDynamics.jl).

``f`` is expanded in real spherical harmonics up to degree ``L``, which makes
the equation a linear ODE in the coefficients ``a``::

    da/dt = D (A_0 + beta sum_i B_i(t) A_i) a,      D = 1 / (2 tau)

with ``A_0`` (diffusion, plus anisotropy for Neel) and ``A_i`` sparse real
matrices, computed by quadrature on the sphere. Brownian models are integrated
with RK4, all voxels at once, from the equilibrium some relaxation times before
the period. Neel models are stiff (``tau_N`` is nanoseconds, and precession
adds oscillating modes), so they are integrated voxel by voxel with an
implicit BDF method, until the response is periodic.

The coupled model evolves a joint density of the moment and easy-axis
directions, using products of real spherical harmonics on the two spheres.
"""

import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from numbers import Integral

import numpy as np
import scipy.sparse as sp
import torch
from scipy.integrate import solve_ivp


# -----------------------------------------------------------------------------
# Real spherical harmonics
# -----------------------------------------------------------------------------
def _degree_order(L: int):
    """The (l, m) of each basis function, ``l = 0..L``, ``m = -l..l``."""
    return [(l, m) for l in range(L + 1) for m in range(-l, l + 1)]


def real_spherical_harmonics(L: int, points: np.ndarray) -> np.ndarray:
    """The orthonormal real spherical harmonics up to degree ``L`` at unit
    vectors ``points`` (``(P, 3)``), as a ``((L + 1)^2, P)`` array in the order
    of ``_degree_order``."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    cos_t = np.clip(z, -1.0, 1.0)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    phi = np.arctan2(y, x)

    # Normalized associated Legendre functions P[l][m], m >= 0 (orthonormal on
    # the sphere together with exp(i m phi)).
    P = [[None] * (l + 1) for l in range(L + 1)]
    P[0][0] = np.full_like(cos_t, math.sqrt(1 / (4 * math.pi)))
    for m in range(1, L + 1):
        P[m][m] = -math.sqrt((2 * m + 1) / (2 * m)) * sin_t * P[m - 1][m - 1]
    for m in range(0, L):
        P[m + 1][m] = math.sqrt(2 * m + 3) * cos_t * P[m][m]
    for m in range(0, L + 1):
        for l in range(m + 2, L + 1):
            a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
            P[l][m] = a * (cos_t * P[l - 1][m] - b * P[l - 2][m])

    Y = np.empty(((L + 1) ** 2, points.shape[0]))
    for j, (l, m) in enumerate(_degree_order(L)):
        if m == 0:
            Y[j] = P[l][0]
        elif m > 0:
            Y[j] = math.sqrt(2) * P[l][m] * np.cos(m * phi)
        else:
            Y[j] = math.sqrt(2) * P[l][-m] * np.sin(-m * phi)
    return Y


def _sphere_quadrature(n: int):
    """Unit vectors and weights of a product quadrature on the sphere (Gauss-
    Legendre in cos(theta), ``n`` nodes; uniform in phi, ``2 n`` nodes), exact
    for polynomials of degree up to ``2 n - 1``."""
    u, w_u = np.polynomial.legendre.leggauss(n)
    phi = 2 * np.pi * np.arange(2 * n) / (2 * n)
    U, PHI = np.meshgrid(u, phi, indexing="ij")
    s = np.sqrt(1 - U**2)
    points = np.stack([s * np.cos(PHI), s * np.sin(PHI), U], axis=-1).reshape(-1, 3)
    weights = np.repeat(w_u, 2 * n) * (2 * np.pi / (2 * n))
    return points, weights


def _surface_gradients(L: int, points: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """The surface gradient of each harmonic at ``points``, ``(3, (L+1)^2,
    P)``: the gradient of ``Y(x / |x|)``, by central differences."""
    grads = []
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        plus = points + e
        minus = points - e
        plus /= np.linalg.norm(plus, axis=1, keepdims=True)
        minus /= np.linalg.norm(minus, axis=1, keepdims=True)
        grads.append(
            (real_spherical_harmonics(L, plus) - real_spherical_harmonics(L, minus))
            / (2 * h)
        )
    return np.stack(grads)


def brownian_matrices(L: int):
    """The Galerkin matrices of the Brownian Fokker-Planck equation in real
    spherical harmonics up to degree ``L``.

    Returns ``(laplacian, drift, moment)``:

    - ``laplacian``: ``(K,)``, ``-l (l + 1)``;
    - ``drift``: ``(3, K, K)``, ``drift[i][j, k] = integral of ((e_i - m_i m) .
      grad Y_j) Y_k``, so that ``-div((e_i - m_i m) f)`` is ``drift[i] @ a``;
    - ``moment``: ``(3, K)``, ``integral of m_i Y_k``: the mean direction is
      ``moment @ a``.
    """
    points, weights = _sphere_quadrature(L + 3)
    Y = real_spherical_harmonics(L, points)  # (K, P)
    grad = _surface_gradients(L, points)  # (3, K, P)
    laplacian = np.array([-l * (l + 1) for l, _ in _degree_order(L)], dtype=float)
    drift = np.empty((3, Y.shape[0], Y.shape[0]))
    for i in range(3):
        # (e_i - m_i m) . grad Y_j = grad_i Y_j, the gradient being tangent
        drift[i] = (grad[i] * weights) @ Y.T
    drift[np.abs(drift) < 1e-10 * np.abs(drift).max()] = 0.0
    moment = (points.T * weights) @ Y.T  # (3, K)
    moment[np.abs(moment) < 1e-12] = 0.0
    return laplacian, drift, moment


def neel_matrices(L: int, easy_axis, anisotropy: float, damping: float):
    """The Galerkin matrices of Brown's (Neel) Fokker-Planck equation in real
    spherical harmonics up to degree ``L``, for a uniaxial anisotropy
    ``anisotropy`` (``sigma = K V_c / (k_B T)``) along ``easy_axis`` and the
    Gilbert damping ``damping`` (``alpha``).

    Returns ``(offset, field, moment)`` such that ``2 tau da/dt = (offset +
    beta sum_i B_i field[i]) a``:

    - ``offset``: ``(K, K)``, diffusion ``-l (l + 1)``, anisotropy drift
      ``2 sigma int (m.n)(n.grad Y_j) Y_k`` and anisotropy precession ``-(2
      sigma / alpha) int Y_j (m.n) n.(m x grad Y_k)``;
    - ``field``: ``(3, K, K)``, the Brownian drift (see ``brownian_matrices``)
      plus the Larmor precession ``-(1/alpha) int Y_j (m x grad Y_k)_i``;
    - ``moment``: ``(3, K)``, as in ``brownian_matrices``.

    The precession terms come from ``m . (grad V x grad f) = -(m x grad V) .
    grad f``; in real harmonics they are real (``m x grad`` is a real
    operator), so the whole model stays real.
    """
    n = np.asarray(easy_axis, dtype=float)
    n = n / np.linalg.norm(n)
    sigma, alpha = float(anisotropy), float(damping)

    points, weights = _sphere_quadrature(L + 3)
    Y = real_spherical_harmonics(L, points)  # (K, P)
    grad = _surface_gradients(L, points)  # (3, K, P), tangent
    laplacian, drift, moment = brownian_matrices(L)

    mn = points @ n  # (P,), m . n
    n_grad = np.einsum("i,ikp->kp", n, grad)  # n . grad Y_k
    cross = np.cross(points[None, :, :], grad.transpose(1, 2, 0))  # (K, P, 3)
    rot = cross.transpose(2, 0, 1)  # (3, K, P): (m x grad Y_k)_i
    n_rot = np.einsum("i,ikp->kp", n, rot)  # n . (m x grad Y_k)

    Yw = Y * weights  # (K, P)
    offset = np.diag(laplacian)
    offset = offset + 2 * sigma * (n_grad * mn * weights) @ Y.T
    offset = offset - (2 * sigma / alpha) * (Yw * mn) @ n_rot.T
    field = np.empty_like(drift)
    for i in range(3):
        field[i] = drift[i] - (1 / alpha) * Yw @ rot[i].T

    scale = max(np.abs(offset).max(), np.abs(field).max())
    offset[np.abs(offset) < 1e-10 * scale] = 0.0
    field[np.abs(field) < 1e-10 * scale] = 0.0
    return offset, field, moment


# -----------------------------------------------------------------------------
# The model
# -----------------------------------------------------------------------------
def _sparse_csr(matrix: np.ndarray) -> torch.Tensor:
    """``matrix`` as a torch CSR tensor (without torch's "beta" warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.as_tensor(matrix).to_sparse_csr()


def default_degree(
    xi_max: float, omega_tau: float = 0.0, anisotropy: float = 0.0
) -> int:
    """A degree that resolves the density for fields up to ``xi_max = beta
    |B|_max``, with drive frequency ``omega`` and relaxation time ``tau``.

    The equilibrium density ``exp(xi m_z)`` has harmonics of degree ``l``
    decaying like ``exp(-l^2 / (2 xi))``; a drive faster than the relaxation
    (``omega tau > 1``) keeps the density from reaching it, as if ``xi`` were
    ``xi / sqrt(1 + (omega tau)^2)``. ``sqrt(50 xi)`` kept the signal within
    0.3 % of a converged degree in the strongest fields of the default
    geometry (and much closer elsewhere).

    A Neel anisotropy ``anisotropy`` (``sigma``) sharpens the density further,
    roughly as a field ``2 sigma`` would (a heuristic: the model warns when
    the highest degree holds too much of the density)."""
    xi = xi_max / math.sqrt(1 + omega_tau**2) + 2 * anisotropy
    return max(8, int(math.ceil(math.sqrt(50 * xi))))


def brownian_fokker_planck_model(
    moment: float,
    beta: float,
    relaxation_time: float,
    period: float,
    max_degree: int,
    warmup_time: float | None = None,
):
    """The Brownian Fokker-Planck model ``B -> m_bar`` for fields sampled over
    one period ``period`` (s), of particles of moment ``moment`` (A m^2), with
    ``beta = moment / (k_B T)`` (1/T) and Brownian relaxation time
    ``relaxation_time`` (s), expanded up to degree ``max_degree``.

    It starts from the equilibrium ``warmup_time`` (s) before the period it
    returns (None: 10 relaxation times), so that the response is periodic.
    Fields with no z component (2D, in-plane) keep only the harmonics that
    are even in ``m_z``, which halves the work. It warns when the highest
    degree holds more than 10 % of the density's amplitude (the signal is
    then off by about 1 % or more): ``max_degree`` is then too small.
    """
    laplacian, drift, moment_rows = brownian_matrices(max_degree)
    D = 1 / (2 * relaxation_time)
    if warmup_time is None:
        warmup_time = 10 * relaxation_time

    degrees = np.array([l for l, _ in _degree_order(max_degree)])
    orders = np.array([abs(m) for _, m in _degree_order(max_degree)])
    eq_points, eq_weights = _sphere_quadrature(max_degree + 3)
    eq_Y = real_spherical_harmonics(max_degree, eq_points) * eq_weights

    def operators(keep: np.ndarray):
        K = int(keep.sum())
        sub = drift[:, keep][:, :, keep]
        return {
            "K": K,
            "lap": torch.as_tensor(D * laplacian[keep])[:, None],
            "drift": _sparse_csr(D * beta * sub.reshape(3 * K, K)),
            "moment": torch.as_tensor(moment_rows[:, keep]),
            "eq_Y": torch.as_tensor(eq_Y[keep]),
            "top": torch.as_tensor(degrees[keep] == max_degree),
        }

    full = operators(np.ones(degrees.size, dtype=bool))
    in_plane = operators((degrees + orders) % 2 == 0)  # even in m_z
    eq_points_t = torch.as_tensor(eq_points)

    def model(B: torch.Tensor) -> torch.Tensor:
        B = B.to(torch.float64)
        n, samples, _ = B.shape
        dt_sample = period / samples
        ops = in_plane if bool((B[..., 2] == 0).all()) else full
        K, lap, drift_t = ops["K"], ops["lap"], ops["drift"]

        # B at any time: its nonzero Fourier components (trigonometric
        # interpolation of the samples, exact for sinusoidal drive fields)
        coeff = torch.fft.rfft(B, dim=1) / samples  # (n, F, 3)
        keep = coeff.abs().amax(dim=(0, 2)) > 1e-12 * coeff.abs().max()
        keep_idx = torch.nonzero(keep).squeeze(1)
        c = coeff[:, keep_idx, :]  # (n, F', 3)
        weight = torch.where(keep_idx == 0, 1.0, 2.0).to(torch.float64)
        if samples % 2 == 0:
            weight = torch.where(keep_idx == samples // 2, 1.0, weight)
        omega = 2 * math.pi * keep_idx.to(torch.float64) / period

        def field(t: float) -> torch.Tensor:  # (3, n)
            phase = torch.exp(1j * omega * t) * weight  # (F',)
            return torch.einsum("f,nfi->in", phase, c).real

        # Step size: RK4 is stable for |lambda| dt < 2.5. The spectrum's
        # radius is about sqrt((D L(L+1))^2 + (D beta |B| L)^2) (checked
        # against the eigenvalues); 1.2 is a margin.
        b_max = float(torch.linalg.vector_norm(B, dim=-1).max())
        radius = 1.2 * math.hypot(
            D * max_degree * (max_degree + 1), D * beta * b_max * max_degree
        )
        substeps = max(1, math.ceil(radius * dt_sample / 2.5))
        dt = dt_sample / substeps

        def rhs(a: torch.Tensor, t: float) -> torch.Tensor:
            Ba = (drift_t @ a).reshape(3, K, n)
            b = field(t)
            return lap * a + b[0] * Ba[0] + b[1] * Ba[1] + b[2] * Ba[2]

        def step(a: torch.Tensor, t: float) -> torch.Tensor:
            k1 = rhs(a, t)
            k2 = rhs(a + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = rhs(a + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = rhs(a + dt * k3, t + dt)
            return a + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        # Start from the equilibrium exp(beta B(t0) . m) / Z, warmup_time
        # before the period (the field is periodic, so t0 < 0 is fine)
        warmup_steps = math.ceil(warmup_time / dt)
        t = -warmup_steps * dt
        B0 = field(t)
        expo = beta * (eq_points_t @ B0)  # (P, n)
        f0 = torch.exp(expo - expo.amax(dim=0, keepdim=True))
        a = ops["eq_Y"] @ f0  # (K, n)
        a = a / (a[0] * math.sqrt(4 * math.pi))  # integral of f = 1
        for _ in range(warmup_steps):
            a = step(a, t)
            t += dt

        out = torch.empty(n, samples, 3, dtype=torch.float64)
        top = 0.0
        for s in range(samples):
            t = s * dt_sample
            out[:, s, :] = (ops["moment"] @ a).T
            top = max(
                top, float((a[ops["top"]] ** 2).sum(0).max() / (a**2).sum(0).max())
            )
            for _ in range(substeps):
                a = step(a, t)
                t += dt
        if not torch.isfinite(out).all():
            raise RuntimeError(
                "The Fokker-Planck integration diverged (unstable step); please "
                "report the geometry"
            )
        if top > 0.1**2:  # squared coefficients
            warnings.warn(
                f"The Fokker-Planck density has {math.sqrt(top):.1e} of its amplitude "
                f"in degree {max_degree}: increase fp_max_degree for accuracy."
            )
        return moment * out

    return model


# -----------------------------------------------------------------------------
# Neel rotation
# -----------------------------------------------------------------------------
def _field_interpolation(B: torch.Tensor, period: float):
    """The nonzero Fourier components of the sampled fields ``B`` (``(n, T,
    3)``): ``(coefficients (n, F', 3), weights (F',), angular frequencies
    (F',))``, so that ``B_v(t) = Re(sum_f weight_f c_vf exp(i omega_f t))``
    (exact for sinusoidal drive fields)."""
    samples = B.shape[1]
    coeff = torch.fft.rfft(B, dim=1) / samples
    keep = coeff.abs().amax(dim=(0, 2)) > 1e-12 * coeff.abs().max()
    keep_idx = torch.nonzero(keep).squeeze(1)
    weight = torch.where(keep_idx == 0, 1.0, 2.0).to(torch.float64)
    if samples % 2 == 0:
        weight = torch.where(keep_idx == samples // 2, 1.0, weight)
    omega = 2 * math.pi * keep_idx.to(torch.float64) / period
    return coeff[:, keep_idx, :].numpy(), weight.numpy(), omega.numpy()


def _neel_voxel(task):
    """One voxel of the Neel model: its mean direction over one period,
    ``(T, 3)``, once periodic, and the largest share of the density in the
    highest degree. Module level, so that worker processes can run it."""
    (c, weight, omega, ops, settings) = task
    A0, F, moment_rows, eq_Yw, eq_points, top = ops
    D, beta, sigma, n, period, samples, rtol, atol, tol, max_periods = settings

    def field(t):
        return ((np.exp(1j * omega * t) * weight) @ c).real  # (3,)

    def rhs(t, a):
        b = beta * field(t)
        return D * (A0 @ a + b[0] * (F[0] @ a) + b[1] * (F[1] @ a) + b[2] * (F[2] @ a))

    def jac(t, a):
        b = beta * field(t)
        return D * (A0 + b[0] * F[0] + b[1] * F[1] + b[2] * F[2])

    # Start from the equilibrium of the field at t = 0 (anisotropic Boltzmann)
    expo = beta * (eq_points @ field(0.0)) + sigma * (eq_points @ n) ** 2
    a = eq_Yw @ np.exp(expo - expo.max())
    a = a / (a[0] * math.sqrt(4 * math.pi))  # integral of f = 1

    t_samples = np.arange(samples) * (period / samples)
    previous = None
    for p in range(max_periods):
        t_eval = p * period + np.append(t_samples, period)
        sol = solve_ivp(
            rhs, (p * period, (p + 1) * period), a, method="BDF", jac=jac,
            t_eval=t_eval, rtol=rtol, atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"The Neel Fokker-Planck integration failed: {sol.message}")
        a = sol.y[:, -1]
        directions = (moment_rows @ sol.y[:, :-1]).T  # (T, 3)
        if previous is not None and np.abs(directions - previous).max() < tol:
            break
        previous = directions
    else:
        warnings.warn(
            f"The Neel Fokker-Planck response is not periodic after {max_periods} "
            "periods (a large anisotropy barrier relaxes slowly)."
        )
    y = sol.y[:, :-1]
    top_share = float(((y[top] ** 2).sum(0) / (y**2).sum(0)).max())
    return directions, top_share


def neel_fokker_planck_model(
    moment: float,
    beta: float,
    relaxation_time: float,
    period: float,
    max_degree: int,
    anisotropy: float,
    damping: float,
    easy_axis=(0.0, 0.0, 1.0),
    rtol: float = 1e-6,
    atol: float = 1e-9,
    tol: float = 1e-6,
    max_periods: int = 50,
    workers: int = 1,
):
    """The Neel Fokker-Planck model ``B -> m_bar`` for fields sampled over one
    period ``period`` (s), of particles of moment ``moment`` (A m^2), with
    ``beta = moment / (k_B T)`` (1/T), Neel time ``relaxation_time`` (s,
    ``tau_N`` above), uniaxial anisotropy ``anisotropy`` (``K V_c / (k_B
    T)``) along ``easy_axis`` (x, y, z; the same for every particle) and
    Gilbert damping ``damping``, expanded up to degree ``max_degree``.

    Each voxel is integrated with scipy's BDF (tolerances ``rtol``, ``atol``)
    from the equilibrium, period after period, until its mean direction
    changes by less than ``tol`` (at most ``max_periods``). ``workers > 1``
    runs voxels in that many processes. Expect seconds to minutes per voxel.

    Unlike the Brownian model, in-plane fields do not halve the work:
    precession turns the moments out of the plane, so the density is not even
    in ``m_z``.
    """
    # This code is missing the warmup_time parameter: the model starts from the equilibrium of the field at t=0 by default.
    offset, field, moment_rows = neel_matrices(max_degree, easy_axis, anisotropy, damping)
    A0 = sp.csr_matrix(offset)
    F = [sp.csr_matrix(field[i]) for i in range(3)]
    degrees = np.array([l for l, _ in _degree_order(max_degree)])
    eq_points, eq_weights = _sphere_quadrature(max_degree + 3)
    eq_Yw = real_spherical_harmonics(max_degree, eq_points) * eq_weights
    ops = (A0, F, moment_rows, eq_Yw, eq_points, degrees == max_degree)
    n = np.asarray(easy_axis, dtype=float) / np.linalg.norm(easy_axis)
    D = 1 / (2 * relaxation_time)

    def model(B: torch.Tensor) -> torch.Tensor:
        B = B.to(torch.float64)
        n_vox, samples, _ = B.shape
        c, weight, omega = _field_interpolation(B, period)
        settings = (D, beta, float(anisotropy), n, period, samples, rtol, atol, tol, max_periods)
        tasks = [(c[v], weight, omega, ops, settings) for v in range(n_vox)]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_neel_voxel, tasks))
        else:
            results = [_neel_voxel(task) for task in tasks]
        out = torch.as_tensor(np.stack([r[0] for r in results]))  # (n, T, 3)
        top = max(r[1] for r in results)
        if top > 0.1**2:  # squared coefficients
            warnings.warn(
                f"The Fokker-Planck density has {math.sqrt(top):.1e} of its amplitude "
                f"in degree {max_degree}: increase fp_max_degree for accuracy."
            )
        return moment * out

    return model


def _coupled_matrices(degree, anisotropy, damping, brownian_diffusion, neel_diffusion):
    """Project Weizenecker's model 1 onto products Y(n) Y(m).

    For U = sigma (n.m)^2, the axis drift is D_B grad_n U and the moment
    drift is D_N [grad_m U + m x grad_m U / alpha], with the same moment
    operators applied to the field potential beta B.m. Expand (n.m)^2 as
    the sum of n_i n_j m_i m_j to assemble the weak form with sparse
    Kronecker products of single-sphere integrals.
    """
    points, weights = _sphere_quadrature(degree + 3)
    harmonics = real_spherical_harmonics(degree, points)
    weighted = harmonics * weights
    gradients = _surface_gradients(degree, points).transpose(1, 2, 0)
    rotations = np.cross(gradients, points)
    degrees = np.array([l for l, _ in _degree_order(degree)])
    even = degrees % 2 == 0
    laplacian = -(degrees * (degrees + 1)).astype(float)

    def sparse(matrix):
        # Drop quadrature and finite-difference residuals at structural zeros.
        matrix[np.abs(matrix) < 1e-8] = 0.0
        return sp.csr_matrix(matrix)

    def kron(axis, moment):
        return sp.kron(axis, moment, format="csr")

    axis_identity = sp.eye(even.sum(), format="csr")
    moment_identity = sp.eye(len(degrees), format="csr")
    offset = brownian_diffusion * kron(
        sp.diags(laplacian[even]), moment_identity
    ) + neel_diffusion * kron(axis_identity, sp.diags(laplacian))

    if anisotropy:
        # The product gradient is tangent after contraction with grad Y.
        for i in range(3):
            for j in range(i, 3):
                product = points[:, i] * points[:, j]
                grad_product = (
                    gradients[:, :, i] * points[:, j]
                    + gradients[:, :, j] * points[:, i]
                )
                rot_product = (
                    rotations[:, :, i] * points[:, j]
                    + rotations[:, :, j] * points[:, i]
                )
                multiply = (weighted * product) @ harmonics.T
                drift = (grad_product * weights) @ harmonics.T
                precession = (rot_product * weights) @ harmonics.T
                axis_indices = np.ix_(even, even)
                # The i,j and j,i terms of the potential are identical.
                strength = anisotropy * (1 if i == j else 2)
                offset += strength * (
                    brownian_diffusion
                    * kron(sparse(drift[axis_indices]), sparse(multiply))
                    + neel_diffusion
                    * kron(
                        sparse(multiply[axis_indices]),
                        sparse(drift + precession / damping),
                    )
                )

    field = [
        neel_diffusion
        * kron(
            axis_identity,
            sparse((gradients[:, :, i] + rotations[:, :, i] / damping) @ weighted.T),
        )
        for i in range(3)
    ]
    # Only the constant axis mode and degree-one moment modes contribute.
    moment_rows = math.sqrt(4 * math.pi) * points.T @ weighted[:4].T
    moment_rows[:, 0] = 0.0
    # Integrate out the axis direction in the Boltzmann projection once.
    alignment = (points @ points.T) ** 2
    equilibrium = weighted[even] @ np.exp(anisotropy * (alignment - 1))
    top = (degrees[even, None] == degrees[even][-1]) | (degrees == degree)
    return offset, field, moment_rows, equilibrium, weighted, points, top.ravel()


def coupled_brown_neel_fokker_planck_model(
    moment: float,
    beta: float,
    brownian_relaxation_time: float,
    neel_relaxation_time: float,
    period: float,
    max_degree: int,
    anisotropy: float,
    damping: float,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    tol: float = 1e-6,
    max_periods: int = 50,
):
    """Return the periodic magnetization model of Weizenecker (2018).

    This is model 1, equations (14) and (15), DOI 10.1088/1361-6560/aaa186.
    The real orthonormal basis retains all moment modes through
    ``max_degree`` and the even easy-axis degrees through the same cutoff,
    since the uniaxial potential is invariant under axis reversal.

    ``moment`` is the particle magnetic moment (A m²), ``beta`` is
    ``moment / (k_B T)`` (1/T), and the Brownian and Neel relaxation times
    and drive ``period`` are in seconds. ``anisotropy`` is
    ``K V_c / (k_B T)`` and ``damping`` is the Gilbert damping.
    ``rtol`` and ``atol`` control the CPU BDF integrator. The joint density
    starts in equilibrium at the first field sample. Integration repeats
    until the coefficient vector changes by at most ``tol`` relative to
    its norm over a period boundary, up to ``max_periods`` periods.

    The returned callable takes a real CPU tensor of periodic fields in
    tesla, shaped ``(voxels, samples, 3)``, and returns the mean magnetic
    moment at the same samples as a float64 tensor of the same shape.
    """
    for name, value in (
        ("moment", moment),
        ("beta", beta),
        ("brownian_relaxation_time", brownian_relaxation_time),
        ("neel_relaxation_time", neel_relaxation_time),
        ("period", period),
        ("damping", damping),
        ("rtol", rtol),
        ("atol", atol),
        ("tol", tol),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(anisotropy) or anisotropy < 0:
        raise ValueError("anisotropy must be finite and nonnegative")
    if not isinstance(max_degree, Integral) or max_degree < 2:
        raise ValueError("max_degree must be an integer of at least 2")
    if not isinstance(max_periods, Integral) or max_periods < 1:
        raise ValueError("max_periods must be a positive integer")

    offset, field, moment_rows, equilibrium, weighted, points, top = _coupled_matrices(
        max_degree,
        anisotropy,
        damping,
        0.5 / brownian_relaxation_time,
        0.5 / neel_relaxation_time,
    )

    def model(B: torch.Tensor) -> torch.Tensor:
        if B.ndim != 3 or B.shape[-1] != 3 or B.shape[1] < 2:
            raise ValueError("B must have shape (voxels, samples >= 2, 3)")
        if B.device.type != "cpu" or B.is_complex() or not torch.isfinite(B).all():
            raise ValueError("B must be a finite real CPU tensor")
        B = B.detach().to(torch.float64)
        if B.shape[0] == 0:
            return B
        coefficients, weight, omega = _field_interpolation(B, period)
        t_eval = np.linspace(0.0, period, B.shape[1] + 1)
        directions = []
        largest_top_share = 0.0
        unconverged = 0
        for c in coefficients:
            spectrum = beta * weight[:, None] * c

            def field_at(t):
                return (np.exp(1j * omega * t) @ spectrum).real

            def jac(t, _):
                b = field_at(t)
                return offset + b[0] * field[0] + b[1] * field[1] + b[2] * field[2]

            def rhs(t, state):
                b = field_at(t)
                return (
                    offset @ state
                    + b[0] * (field[0] @ state)
                    + b[1] * (field[1] @ state)
                    + b[2] * (field[2] @ state)
                )

            exponent = points @ field_at(0.0)
            a = ((equilibrium * np.exp(exponent - exponent.max())) @ weighted.T).ravel()
            a /= 4 * math.pi * a[0]
            for _ in range(max_periods):
                solution = solve_ivp(
                    rhs,
                    (0.0, period),
                    a,
                    method="BDF",
                    jac=jac,
                    t_eval=t_eval,
                    rtol=rtol,
                    atol=atol,
                )
                if not solution.success:
                    raise RuntimeError(
                        f"Coupled Brown–Neel integration failed: {solution.message}"
                    )
                end = solution.y[:, -1]
                if np.linalg.norm(end - a) <= tol * np.linalg.norm(a):
                    break
                a = end
            else:
                unconverged += 1

            states = solution.y[:, :-1]
            directions.append((moment_rows @ states[:4]).T)
            top_share = np.linalg.norm(states[top], axis=0) / np.linalg.norm(
                states, axis=0
            )
            largest_top_share = max(largest_top_share, top_share.max())

        if unconverged:
            warnings.warn(
                f"The coupled Brown–Neel density did not reach periodicity in "
                f"{max_periods} periods for {unconverged} voxel(s)."
            )
        if largest_top_share > 0.1:
            warnings.warn(
                f"The highest retained coupled Brown–Neel modes hold "
                f"{largest_top_share:.1%} of the coefficient norm. "
                "Increase fp_max_degree and check convergence."
            )
        return moment * torch.from_numpy(np.stack(directions))

    return model
