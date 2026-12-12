# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME
# =============================================================================
"""Particle magnetization models for model-based MPI system matrices.

A model is a function ``model(B) -> m_bar`` from the field along one period,
``B`` of shape ``(voxels, samples, 3)`` in T (x, y, z), to the mean magnetic
moment of one particle, ``m_bar`` of the same shape in A m^2. It sees the whole
period, so models with memory (Fokker-Planck, LLG) fit the same signature as
the equilibrium (Langevin) model, which works sample by sample.
"""

import math

import numpy as np
import torch


def langevin_over_argument(xi: torch.Tensor) -> torch.Tensor:
    """``L(xi) / xi`` with ``L(xi) = coth(xi) - 1/xi`` (the Langevin
    function), smooth at 0 where it is 1/3."""
    small = xi.abs() < 1e-3
    xi_safe = torch.where(small, torch.ones_like(xi), xi)
    large = (1 / torch.tanh(xi_safe) - 1 / xi_safe) / xi_safe
    series = 1 / 3 - xi**2 / 45
    return torch.where(small, series, large)


def langevin_model(moment: float, beta: float):
    """The Langevin (equilibrium, no relaxation) model of particles of moment
    ``moment`` (A m^2) with ``beta = moment / (k_B T)`` (1/T)::

        m_bar(B) = moment * L(beta |B|) * B / |B|
    """

    def model(B: torch.Tensor) -> torch.Tensor:
        xi = beta * torch.linalg.vector_norm(B, dim=-1, keepdim=True)
        return moment * beta * langevin_over_argument(xi) * B

    return model


def model_of(geometry):
    """The magnetization model ``geometry.particle_model`` names, with the
    geometry's tracer parameters."""

    if geometry.particle_model == "langevin":
        return langevin_model(geometry.particle_moment, geometry.beta)
    if geometry.particle_model in (
        "brownian_fokker_planck",
        "brownian_fokker_planck_CUDA",
    ):
        from LION.operators.mpi.fokker_planck import (
            brownian_fokker_planck_model,
            default_degree,
        )

        max_degree = geometry.fp_max_degree
        if max_degree is None:
            omega_tau = (
                2
                * math.pi
                * float(np.max(geometry.drive_frequencies[geometry.driven_axes]))
                * geometry.brownian_relaxation_time
            )
            max_degree = default_degree(geometry.beta * geometry.max_field, omega_tau)
        factory = brownian_fokker_planck_model
        if geometry.particle_model.endswith("_CUDA"):
            from LION.operators.mpi.fokker_planck_cuda import (
                brownian_fokker_planck_model_cuda,
            )

            factory = brownian_fokker_planck_model_cuda
        return factory(
            moment=geometry.particle_moment,
            beta=geometry.beta,
            relaxation_time=geometry.brownian_relaxation_time,
            period=geometry.period,
            max_degree=int(max_degree),
        )

    if geometry.particle_model in ("neel_fokker_planck", "neel_fokker_planck_CUDA"):
        from LION.operators.mpi.fokker_planck import (
            default_degree,
            neel_fokker_planck_model,
        )

        max_degree = geometry.fp_max_degree
        if max_degree is None:
            # omega * tau_N ~ 1e-3: no relaxation correction to the degree
            max_degree = default_degree(
                geometry.beta * geometry.max_field, anisotropy=geometry.anisotropy
            )
        factory = neel_fokker_planck_model
        if geometry.particle_model.endswith("_CUDA"):
            from LION.operators.mpi.fokker_planck_cuda import (
                neel_fokker_planck_model_cuda,
            )

            factory = neel_fokker_planck_model_cuda
        return factory(
            moment=geometry.particle_moment,
            beta=geometry.beta,
            relaxation_time=geometry.neel_relaxation_time,
            period=geometry.period,
            max_degree=int(max_degree),
            anisotropy=geometry.anisotropy,
            damping=geometry.gilbert_damping,
            easy_axis=geometry.easy_axis,
        )
    if geometry.particle_model == "coupled_brown_neel_fokker_planck":
        from LION.operators.mpi.fokker_planck import (
            coupled_brown_neel_fokker_planck_model,
        )

        if geometry.fp_max_degree is None:
            raise ValueError("Set fp_max_degree explicitly for the coupled model")
        return coupled_brown_neel_fokker_planck_model(
            moment=geometry.particle_moment,
            beta=geometry.beta,
            brownian_relaxation_time=geometry.brownian_relaxation_time,
            neel_relaxation_time=geometry.neel_relaxation_time,
            period=geometry.period,
            max_degree=int(geometry.fp_max_degree),
            anisotropy=geometry.anisotropy,
            damping=geometry.gilbert_damping,
        )
    raise ValueError(
        f"Unknown particle_model {geometry.particle_model!r}: give the operator a "
        "magnetization_model instead"
    )
