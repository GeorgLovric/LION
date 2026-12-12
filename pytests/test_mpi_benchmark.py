# =============================================================================
# This file is part of LION library
# License : GPL-3
# =============================================================================
"""Check physical volumes and chamber labelling against the distributed CAD files."""
from pathlib import Path

import numpy as np
import pytest

from test_mpi.phantom_ground_truth import cad_volume


def test_openmpi_cad_reference():
    folder = Path(__file__).resolve().parents[1] / "test_mpi/MPI_Data/Phantoms_stl"
    if not folder.is_dir():
        pytest.skip("OpenMPIData phantom STL files required")
    xy = np.arange(-18, 19, 2)
    spacing = (2, 2, 1)
    z = np.arange(-9, 10)
    phantom = cad_volume(folder, "shape", xy, xy, z, spacing)
    assert phantom.sum() * np.prod(spacing) / 50 == pytest.approx(683.9, rel=0.005)
    phantom = cad_volume(folder, "concentration", xy, xy, z, spacing)
    for idx, expected in [(12, (44.4, 100, 29.6, 8.77)), (6, (19.7, 66.6, 13.1, 5.85))]:
        image = phantom[idx]
        assert np.count_nonzero(image) == 4
        np.testing.assert_allclose(image[[12, 6, 6, 12], [12, 12, 6, 6]], expected)
    np.testing.assert_allclose(
        phantom.sum() * np.prod(spacing),
        8 * sum([44.4, 100, 29.6, 8.77, 19.7, 66.6, 13.1, 5.85]),
    )
