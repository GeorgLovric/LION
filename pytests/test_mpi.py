# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME
# =============================================================================
"""The MPI geometry and its model-based system-matrix operator."""

import copy
import warnings

import numpy as np
import pytest
import torch

from LION.operators.mpi import MPIGeometry, MPISystemMatrixOp
from LION.operators.mpi.fokker_planck import brownian_fokker_planck_model
from LION.operators.mpi.magnetization import langevin_model, langevin_over_argument
from LION.operators.mpi.mpi_geometry import check_geometry


def _small_geometry():
    geo = MPIGeometry.default_parameters()
    geo.image_shape = [1, 8, 8]
    return geo


def test_mpi_geometry_and_operator(tmp_path):
    # Geometry: two of the image triple give the third, and it saves and loads
    geo = _small_geometry()
    assert np.allclose(geo.voxel_size, [1e-3, 3e-3, 3e-3])
    geo.save(tmp_path / "geo.json")
    loaded = MPIGeometry()
    loaded.load(tmp_path / "geo.json")
    assert np.allclose(loaded.voxel_size, geo.voxel_size)
    assert loaded.period_samples == geo.period_samples == 1632  # lcm(102, 96)
    assert copy.deepcopy(geo).split_count == geo.split_count

    # Invalid geometries list their problems; a short drive warns
    bad = _small_geometry()
    bad.receive_channels = [0, 0]
    bad.core_diameter = -1
    with pytest.raises(ValueError, match="receive_channels.*\n.*core_diameter"):
        check_geometry(bad)
    short = _small_geometry()
    short.drive_amplitude = [5e-3, 12e-3, 0]
    with pytest.warns(UserWarning, match="axis x"):
        check_geometry(short)

    # Langevin function: L(xi)/xi is 1/3 at 0 and continuous
    xi = torch.tensor([0.0, 9.99e-4, 1.01e-3, 2.0], dtype=torch.float64)
    expected = torch.tensor(
        [1 / 3, 1 / 3, 1 / 3, (1 / np.tanh(2) - 0.5) / 2], dtype=torch.float64
    )
    assert torch.allclose(langevin_over_argument(xi), expected, atol=1e-6)

    # Operator: shapes, adjoint, linearity
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        op = geo.make_operator()
    assert isinstance(op, MPISystemMatrixOp)
    n_freq = geo.split_count
    assert op.range_shape == (2, n_freq, 2)
    assert op.domain_shape == (1, 8, 8)
    g = torch.Generator().manual_seed(0)
    x = torch.rand(op.domain_shape, generator=g)
    y = torch.randn(op.range_shape, generator=g)
    Ax = op(x)
    assert Ax.shape == op.range_shape
    lhs = (Ax.double() * y.double()).sum()
    rhs = (x.double() * op.adjoint(y).double()).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-4)
    assert op(torch.stack([x, 2 * x])).shape == (2, *op.range_shape)  # batches

    # Physics, 1D drive along x: shifting time by half a period mirrors x
    # (Langevin is odd in B), so the k-th harmonic of the x channel satisfies
    # S_k(x) = -(-1)^k S_k(-x)
    one_d = _small_geometry()
    one_d.drive_amplitude = [12e-3, 0, 0]
    one_d.receive_channels = [0]
    one_d.receive_sensitivity = [1.0]
    one_d.min_frequency = 0
    S = one_d.make_operator().system_matrix[0].reshape(-1, 8, 8)  # (k, y, x)
    k = torch.as_tensor(one_d.selected_frequency_indices)  # harmonic numbers
    sign = -((-1.0) ** k)[:, None, None]
    assert torch.allclose(S, sign * S.flip(-1), atol=1e-4 * S.abs().max())

    # Default reconstruction recovers a phantom from noiseless data
    phantom = torch.zeros(op.domain_shape)
    phantom[0, 2:5, 3:6] = 1.0  # in units of reference_concentration
    recon = op.default_reconstruction(op(phantom))
    error = (recon - phantom).norm() / phantom.norm()
    assert error < 0.2, error

    # Splitting along frequencies matches the operator of the split geometry
    idx = [0, 3, 5]
    part = geo.split(idx).make_operator()
    assert torch.allclose(geo.split_measurements(Ax, idx), part(x), rtol=1e-5)


def test_mpi_brownian_fokker_planck():
    # Slow drive (period 100 relaxation times): Fokker-Planck is the Langevin
    # equilibrium, up to a small lag; fast drive (2 relaxation times): the
    # response is damped
    d, Ms, T, tau = 20e-9, 4.77e5, 293.0, 1e-5
    moment = Ms * np.pi * d**3 / 6
    beta = moment / (1.380649e-23 * T)
    samples = 100
    for periods, check in ((100, "equilibrium"), (2, "damped")):
        period = periods * tau
        t = torch.arange(samples, dtype=torch.float64) * period / samples
        B = torch.zeros(1, samples, 3, dtype=torch.float64)
        B[0, :, 0] = 10e-3 * torch.sin(2 * np.pi * t / period)
        B[0, :, 1] = 1e-3
        fp = brownian_fokker_planck_model(moment, beta, tau, period, max_degree=10)(B)
        lang = langevin_model(moment, beta)(B)
        amplitude = fp[0, :, 0].abs().max() / lang[0, :, 0].abs().max()
        if check == "equilibrium":
            assert abs(amplitude - 1) < 0.01, amplitude
            assert (fp - lang).norm() / lang.norm() < 0.1  # lag ~ 2 pi / 100
        else:
            assert amplitude < 0.8, amplitude

    # The geometry selects it; a computed system matrix can be reused
    geo = MPIGeometry.default_parameters()
    geo.image_shape = [1, 2, 2]
    geo.particle_model = "brownian_fokker_planck"
    geo.fp_max_degree = 16
    op = geo.make_operator()
    assert op.range_shape == (2, geo.split_count, 2)
    geo.particle_model = "langevin"
    assert not torch.allclose(op.system_matrix, geo.make_operator().system_matrix)
    geo.particle_model = "brownian_fokker_planck"
    again = MPISystemMatrixOp(geo, system_matrix=op.system_matrix)
    assert torch.equal(again.system_matrix, op.system_matrix)
    with pytest.raises(ValueError, match="shape"):
        MPISystemMatrixOp(geo, system_matrix=op.system_matrix[:, :5])
