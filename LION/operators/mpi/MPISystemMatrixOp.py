# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME (after CTProjectionOp by Thanh Trung (Troy) Vu, Ander Biguri)
# =============================================================================
"""Operator class for model-based magnetic particle imaging (MPI)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from tqdm.auto import tqdm

from LION.operators.mpi.magnetization import model_of
from LION.operators.mpi.mpi_geometry import MPIGeometry, check_geometry
from LION.operators.Operator import Operator
from LION.utils.common_primitives import DeviceLikeType


class MPISystemMatrixOp(Operator):
    """The MPI operator of ``geometry``: the system matrix ``S`` of a
    model-based MPI scanner, and its adjoint, on ``device`` (LION's if None).

    The domain is the particle concentration, in units of
    ``geometry.reference_concentration`` (particles per m^3), shape
    ``geometry.image_shape``, ``(1, ny, nx)`` in 2D. The range is the Fourier
    coefficients of the receive signals (V), real and imaginary parts:
    ``(channels, frequencies, 2)``. As a real operator it is
    ``x -> [Re(S x), Im(S x)]``, with adjoint ``y -> Re(S^H y)``.

    ``S`` is computed once, when the operator is made::

        u_l(r, t)  = -p_l * d m_bar_l(B(r, t)) / dt * dV
        S[l, k, n] = k-th Fourier coefficient of u_l(r_n, t) over one period

    with ``B(r, t) = gradient * r + B_D(t)``, ``p_l`` the receive sensitivity
    of channel ``l`` and ``m_bar`` the mean particle moment of
    ``magnetization_model`` (a function from the field along one period,
    ``(voxels, samples, 3)`` T, to ``m_bar`` of the same shape, A m^2;
    ``None``: the geometry's ``particle_model``). The derivative is taken
    exactly, in the Fourier domain. ``chunk_size``: voxels computed at once.
    Set ``verbose=1`` to report completed voxels after each chunk.
    ``S`` is scaled by ``geometry.reference_concentration``, so the domain is
    in units of it, and kept in complex64 on ``device`` (the CPU if None).

    ``system_matrix``: ``S`` computed before, e.g. ``op.system_matrix`` of an
    operator of the same geometry (saved with ``torch.save``), to skip
    computing it (Fokker-Planck takes minutes). Its shape is checked, not its
    values.
    """

    def __init__(
        self,
        geometry: MPIGeometry,
        magnetization_model: Callable[[torch.Tensor], torch.Tensor] | None = None,
        device: DeviceLikeType | None = None,
        chunk_size: int = 1024,
        system_matrix: torch.Tensor | None = None,
        verbose: int = 0,
    ):
        super().__init__(device=device)
        if not isinstance(geometry, MPIGeometry):
            raise ValueError(
                "Input geometry is not of class "
                "LION.operators.mpi.mpi_geometry.MPIGeometry"
            )
        check_geometry(geometry)
        self.geometry = geometry
        self.magnetization_model = magnetization_model
        self.chunk_size = chunk_size

        if system_matrix is None:
            model = (
                magnetization_model
                if magnetization_model is not None
                else model_of(geometry)
            )
            use_cuda = magnetization_model is None and geometry.particle_model.endswith("_CUDA")
            S = compute_system_matrix(
                geometry, model, chunk_size=chunk_size, verbose=verbose,
                compute_device="cuda" if use_cuda else "cpu",
            )
        else:
            S = torch.as_tensor(system_matrix)
            expected = (
                len(geometry.receive_channels),
                len(geometry.selected_frequency_indices),
                int(np.prod(geometry.image_shape)),
            )
            if tuple(S.shape) != expected:
                raise ValueError(
                    f"system_matrix has shape {tuple(S.shape)}; this geometry's is "
                    f"{expected} (channels, frequencies, voxels)"
                )
        self.register_buffer(
            "system_matrix",
            S.to(torch.complex64).to(device if device is not None else "cpu"),
        )

    def __call__(self, x: torch.Tensor, out=None) -> torch.Tensor:
        """The measurements of the concentration ``x`` (``out``: unused, for
        tomosipo's ``to_autograd`` signature)."""
        return self.forward(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The measurements ``(..., channels, frequencies, 2)`` of the
        concentration(s) ``x`` (``(..., *image_shape)``, batched or not). Call
        the operator, ``op(x)``, rather than this method."""
        S = self.system_matrix
        batch = x.shape[: x.ndim - len(self.domain_shape)]
        x = x.reshape(*batch, -1).to(S.dtype)
        y = torch.einsum("cfn,...n->...cf", S, x)
        return torch.view_as_real(y.contiguous())

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """``Re(S^H y)`` of the measurements ``y`` (``(..., channels,
        frequencies, 2)``), as concentrations ``(..., *image_shape)``."""
        S = self.system_matrix
        y = torch.view_as_complex(y.to(S.real.dtype).contiguous())
        x = torch.einsum("cfn,...cf->...n", S.conj(), y).real
        return x.reshape(*x.shape[:-1], *self.domain_shape)

    def autograd(self):
        """The operator and its adjoint: torch operations only, so torch
        differentiates them as they are."""
        return self, self.adjoint

    def default_reconstruction_fn(self):
        """``tikhonov``: Tikhonov-regularized least squares, clipped at 0."""
        # CHANGE TO KACZMARZ ROW-NORMALIZED W/ \lambda=10. 
        from LION.operators.mpi.tikhonov import tikhonov

        return tikhonov

    @property
    def domain_shape(self) -> tuple[int, ...]:
        """The shape of the concentration: ``geometry.image_shape``."""
        return tuple(int(n) for n in self.geometry.image_shape)

    @property
    def range_shape(self) -> tuple[int, ...]:
        """The shape of the measurements: ``(channels, frequencies, 2)``."""
        channels, frequencies, _ = self.system_matrix.shape
        return (int(channels), int(frequencies), 2)



def compute_drive_field(geometry: MPIGeometry, t: torch.Tensor) -> torch.Tensor:
    """Drive field in tesla at times t, with shape (samples, 3) in x, y, z."""
    amplitude = torch.as_tensor(
        geometry.drive_amplitude, dtype=t.dtype, device=t.device
    )

    if geometry.mode == "lissajous":
        frequency = torch.as_tensor(
            geometry.drive_frequencies, dtype=t.dtype, device=t.device
        )
        phase = torch.as_tensor(
            geometry.drive_phase, dtype=t.dtype, device=t.device
        )
        return amplitude * torch.sin(
            2 * torch.pi * t[:, None] * frequency + phase
        )

    if geometry.mode == "radial":
        # One full sinusoidal cycle per spoke, using the x-axis drive clock.
        sweep_frequency = geometry.base_frequency / geometry.drive_dividers[0]
        cycles = t * sweep_frequency
        spoke = torch.floor(cycles)
        angle = torch.pi * spoke / geometry.radial_spokes
        sweep = torch.sin(2 * torch.pi * cycles)

        return torch.stack(
            (
                amplitude[0] * sweep * torch.cos(angle),
                amplitude[1] * sweep * torch.sin(angle),
                torch.zeros_like(sweep),
            ),
            dim=-1,
        )

    raise ValueError(f"Unsupported MPI trajectory mode: {geometry.mode!r}")



def compute_system_matrix(
    geometry: MPIGeometry,
    model: Callable[[torch.Tensor], torch.Tensor],
    chunk_size: int = 1024,
    verbose: int = 0,
    compute_device: DeviceLikeType = "cpu",
) -> torch.Tensor:
    """The complex system matrix ``(channels, frequencies, voxels)`` of
    ``geometry`` with the magnetization model ``model``, per
    ``geometry.reference_concentration``, computed in float64 on ``compute_device``,
    ``chunk_size`` voxels at a time. Set ``verbose=1`` for a progress bar."""
    positions = torch.from_numpy(geometry.voxel_positions())  # (N, 3) x, y, z
    gradient = torch.as_tensor(np.asarray(geometry.gradient, dtype=float))
    # amplitude = torch.as_tensor(np.asarray(geometry.drive_amplitude, dtype=float))
    # phase = torch.as_tensor(np.asarray(geometry.drive_phase, dtype=float))
    # frequency = torch.as_tensor(geometry.drive_frequencies)

    # samples = geometry.samples
    # t = torch.arange(samples, dtype=torch.float64) * (geometry.period / samples)
    # drive = amplitude * torch.sin(2 * np.pi * frequency * t[:, None] + phase)  # (T, 3)
    
    positions = torch.from_numpy(geometry.voxel_positions())
    gradient = torch.as_tensor(np.asarray(geometry.gradient, dtype=float))

    samples = geometry.samples
    t = torch.arange(samples, dtype=torch.float64) * (geometry.period / samples)
    drive = compute_drive_field(geometry, t)
    
    # PLOT The Drive Field Trajectory
    if geometry.plot_trajectory:
        import matplotlib.pyplot as plt
        ffp_mm = -1000 * drive / gradient  # (samples, 3), for your nonzero gradients
        
        # Just to close the loop for plotting, add the first point at the end (otherwise the plot will not connect to the starting point)
        if geometry.mode == "lissajous":
            ffp_mm = torch.cat([ffp_mm, ffp_mm[:1]], dim=0)
            
        plt.plot(ffp_mm[:, 0], ffp_mm[:, 1])
        plt.gca().set_aspect("equal")
        plt.xlabel("x (mm)")
        plt.ylabel("y (mm)")
        
        

    selected = torch.as_tensor(geometry.selected_frequency_indices)
    # d/dt in the Fourier domain: i 2 pi f_k
    derivative = 2j * np.pi * torch.as_tensor(geometry.frequencies)[selected]
    channels = torch.as_tensor(np.asarray(geometry.receive_channels, dtype=int))
    sensitivity = torch.as_tensor(np.asarray(geometry.receive_sensitivity, dtype=float))
    voxel_volume = float(np.prod(np.asarray(geometry.voxel_size, dtype=float)))
    scale = voxel_volume * float(geometry.reference_concentration)

    positions = positions.to(compute_device)
    gradient = gradient.to(compute_device)
    drive = drive.to(compute_device)
    selected = selected.to(compute_device)
    channels = channels.to(compute_device)
    sensitivity = sensitivity.to(compute_device)
    derivative = derivative.to(compute_device)
    columns = []
    with tqdm(
        total=len(positions), desc="Building MPI system matrix", unit="voxel",
        disable=verbose < 1,
    ) as progress:
        for start in range(0, positions.shape[0], chunk_size):
            r = positions[start : start + chunk_size]
            B = gradient * r[:, None, :] + drive[None]  # (n, T, 3)
            m_bar = model(B)
            coefficients = torch.fft.rfft(m_bar, dim=1)[:, selected, :] / samples
            dm_dt = derivative[None, :, None] * coefficients  # (n, F, 3)
            u = -sensitivity * dm_dt[:, :, channels] * scale  # (n, F, C)
            columns.append(u.permute(2, 1, 0).cpu())
            progress.update(len(r))
    return torch.cat(columns, dim=2)
