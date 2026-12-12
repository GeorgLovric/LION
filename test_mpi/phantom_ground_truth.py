# =============================================================================
# This file is part of LION library
# License : GPL-3
# =============================================================================
"""Nominal fluid cavities in the three OpenMPIData STL holders, in millimetres."""

from itertools import product

import numpy as np


def _triangles(path):
    # The distributed SolidWorks files are binary STL with millimetre coordinates.
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    with path.open("rb") as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), "little")
        if path.stat().st_size != 84 + count * record.itemsize:
            raise ValueError(f"Expected an OpenMPIData binary STL at {path}")
        return np.fromfile(stream, dtype=record, count=count)["v"].astype(float)


def _shape_cavity(v, x, y, z):
    # The sloping wall identifies the frustum independently of the fill ports.
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    length = np.linalg.norm(n, axis=1)
    wall = v[
        np.isclose(abs(n[:, 2]), np.sin(np.deg2rad(10)) * length, rtol=0.01, atol=1e-10)
        & (length > 0)
    ]
    lo, hi = wall[:, :, 2].min(), wall[:, :, 2].max()
    pts = wall.reshape(-1, 3)
    rings = [pts[np.isclose(pts[:, 2], height), :2] for height in (lo, hi)]
    radii = [np.ptp(ring, axis=0).max() / 2 for ring in rings]
    if not np.allclose([hi - lo, *radii], [22, 4.879, 1], atol=0.05):
        raise ValueError("Unexpected cone dimensions in shape STL")
    # Mount is in +scanner x. Centre the frustum axially and transversely.
    radius = radii[0] + (x / (hi - lo) + 0.5) * (radii[1] - radii[0])
    return 50.0 * ((abs(x) <= (hi - lo) / 2) & (y * y + z * z <= radius * radius))


def _chambers(v, x, y, z):
    # CAD (u,v,w) -> scanner (+v,-u,+w), centred on the chamber array.
    # Check the machined corners, including both open chamber faces.
    vertices = set(map(tuple, np.round(v.reshape(-1, 3), 3)))
    signs = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    result = np.zeros((z.size, y.size, x.size))
    concentrations = (44.4, 100, 29.6, 8.77, 19.7, 66.6, 13.1, 5.85)
    for i, value in enumerate(concentrations):
        sx, sy = signs[i % 4]
        cx, cy, cz = 6 * sx, 6 * sy, 3 if i < 4 else -3
        centre = np.array([12 - cy, 12 + cx, 7.5 + cz])
        if not all(tuple(centre + d) in vertices for d in product((-1, 1), repeat=3)):
            raise ValueError(f"Missing corners of CAD chamber {i+1}")
        result += value * ((abs(x - cx) < 1) & (abs(y - cy) < 1) & (abs(z - cz) < 1))
    return result


def _tube_cavities(v, x, y, z):
    """Intersect grid rays with the STL walls inside the tube-bearing block."""
    # Scanner X follows CAD w toward the mount, Y follows -u and Z follows -v.
    # The mount axis passes through (u,v)=(12,8.5); the body spans w=0..27.
    u, w = 12 - y.ravel(), x.ravel() + 13.5
    depths = 8.5 - z.ravel()
    crossings = [[[] for _ in w] for _ in u]
    for tri in v:
        p, a, b = tri[0], tri[1] - tri[0], tri[2] - tri[0]
        det = a[0] * b[2] - a[2] * b[0]
        if abs(det) < 1e-12:
            continue
        uu = np.flatnonzero(
            (u >= tri[:, 0].min()) & (u <= tri[:, 0].max()) & (u > 1) & (u < 23)
        )
        ww = np.flatnonzero(
            (w >= tri[:, 2].min()) & (w <= tri[:, 2].max()) & (w > 0) & (w < 27)
        )
        if not len(uu) or not len(ww):
            continue
        du, dw = u[uu, None] - p[0], w[ww] - p[2]
        s = (du * b[2] - dw * b[0]) / det
        t = (dw * a[0] - du * a[2]) / det
        for i, j in zip(*np.nonzero((s >= 0) & (t >= 0) & (s + t <= 1))):
            crossings[uu[i]][ww[j]].append(p[1] + s[i, j] * a[1] + t[i, j] * b[1])
    filled = np.zeros((len(depths), len(u), len(w)), dtype=bool)
    for i, row in enumerate(crossings):
        for j, hits in enumerate(row):
            h = np.unique(np.round(hits, 6))
            # Inside the block, successive pairs are solid. Interior gaps are fluid.
            for left, right in zip(h[1:-1:2], h[2:-1:2]):
                filled[:, i, j] |= (depths >= left) & (depths < right)
    return 50.0 * filled


def cad_volume(
    folder, phantom, x_mm, y_mm, z_mm, spacing_mm, samples=12, shift=(0, 0, 0)
):
    """Return nominal mmol Fe/L on the scanner grid in (z, y, x) order.

    The scanner-space translation of the centred CAD is given by shift in mm.
    Supersampling integrates voxel occupancy, including the slab thickness.
    """
    files = list((folder / f"{phantom}Phantom").glob("*.STL"))
    if len(files) != 1:
        raise ValueError(f"Expected one binary STL for {phantom} in {folder}")
    tri = _triangles(files[0])
    fine = (np.arange(samples) + 0.5) / samples - 0.5
    x, y, z = [
        (np.asarray(axis)[:, None] + step * fine - offset).ravel()
        for axis, step, offset in zip((x_mm, y_mm, z_mm), spacing_mm, shift)
    ]
    # Move rays a negligible distance off shared triangle edges.
    x = x[None, None, :] + 1e-7
    y = y[None, :, None] + 2e-7
    z = z[:, None, None] + 3e-7
    fn = {
        "shape": _shape_cavity,
        "resolution": _tube_cavities,
        "concentration": _chambers,
    }[phantom]
    values = fn(tri, x, y, z)
    return values.reshape(
        len(z_mm), samples, len(y_mm), samples, len(x_mm), samples
    ).mean(axis=(1, 3, 5))
