"""
LION operator for an MPI system matrix loaded with mdf_reader.

    from mdf_reader import load_system_matrix, load_measurement
    from mdf_lion import MDFOperator

    sm = load_system_matrix(filenameSM)
    me = load_measurement(filenameMeas, sm=sm)
    good = sm.snr > 3
    op, y = MDFOperator.from_mdf(sm, sm.S[good], me.u[good])

The complex system  S c = u  (S: rows x voxels, c real) is handed to LION as the
equivalent real system

    A c = y,   A = s [Re S; Im S],   y = s [Re u; Im u]

because LION's solvers (CG, FISTA, SPGL1, Wavelet2D, debiasing) are written for
real float32 tensors. Least squares on the stacked system is the same as on the
complex one with c constrained to be real, which is what a concentration is.
The common factor s (default 1 / max|S|) only keeps float32 well-scaled; it
cancels between A and y, so c keeps its physical units.

The domain is the image (H, W) on the calibration grid, slowest axis first
(for order "xyz": H = Ny, W = Nx), i.e. exactly SystemMatrix.image()'s layout,
so a flat c reshaped C-order is the image and Wavelet2D can act on it directly.
"""

from __future__ import annotations

import numpy as np
import torch

from LION.operators import Operator


def grid_shape(sm):
    """Image shape of the calibration grid, slowest -> fastest, singleton axes dropped
    (same layout as SystemMatrix.image)."""
    dims = dict(zip(sm.order, range(3)))
    shape = [int(sm.size[dims[a]]) for a in reversed(sm.order)]
    return tuple(n for n in shape if n > 1)


class MDFOperator(Operator):
    """c (H, W) -> y (2 * rows,): the stacked real/imaginary MPI forward model."""

    def __init__(self, S, image_shape, scale=None, device="cpu", dtype=torch.float32):
        super().__init__(device=device)
        S = np.asarray(S)
        if S.ndim != 2:
            raise ValueError(f"S must be (rows, voxels), got {S.shape}")
        if int(np.prod(image_shape)) != S.shape[1]:
            raise ValueError(f"image_shape {image_shape} does not match {S.shape[1]} voxels")
        self.S_complex = S                                   # kept for residuals in numpy
        self.scale = float(1.0 / np.abs(S).max()) if scale is None else float(scale)
        A = self.scale * np.concatenate([S.real, S.imag], axis=0)
        self.register_buffer("A", torch.as_tensor(A, dtype=dtype, device=device))
        self.image_shape = tuple(int(n) for n in image_shape)

    @classmethod
    def from_mdf(cls, sm, S, u, **kw):
        """Operator on sm's grid, and the matching stacked measurement y."""
        op = cls(S, grid_shape(sm), **kw)
        return op, op.measurement(u)

    # ---- conversions --------------------------------------------------------------
    def measurement(self, u):
        """Complex measurement u (rows,) -> stacked, scaled real tensor y (2 rows,)."""
        u = np.asarray(u).ravel()
        if u.size != self.S_complex.shape[0]:
            raise ValueError(f"u has {u.size} rows, S has {self.S_complex.shape[0]}")
        y = self.scale * np.concatenate([u.real, u.imag])
        return torch.as_tensor(y, dtype=self.A.dtype, device=self.A.device)

    def to_numpy_image(self, x):
        """Any reconstruction (tensor/array, flat or (H, W), possibly complex) -> real (H, W)."""
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        return np.real(np.asarray(x)).reshape(self.image_shape)

    def relative_residual(self, x, u):
        """||S c - u|| / ||u|| on the original complex system."""
        c = self.to_numpy_image(x).ravel()
        u = np.asarray(u).ravel()
        return float(np.linalg.norm(self.S_complex @ c - u) / np.linalg.norm(u))

    # ---- LION Operator interface -------------------------------------------------
    def __call__(self, x, out=None):
        return self.forward(x)

    def forward(self, x):
        return self.A @ x.reshape(-1).to(self.A)

    def adjoint(self, y):
        return (self.A.T @ y.reshape(-1).to(self.A)).reshape(self.image_shape)

    def autograd(self):
        return self, self.adjoint                        # plain torch ops

    @property
    def domain_shape(self):
        return self.image_shape

    @property
    def range_shape(self):
        return (self.A.shape[0],)


class ZeroPadded(Operator):
    """op on a zero-padded image: domain (Hp, Wp) -> crop to op's (H, W) -> op.
    Adjoint: op.adjoint, then zero-pad. Used so that LION's Wavelet2D
    (periodisation) is exactly orthogonal, which needs every decomposition level
    to halve an even length, i.e. H and W multiples of 2**level."""

    def __init__(self, op, padded_shape):
        super().__init__(device=op.device)
        self.op = op
        self.inner_shape = tuple(op.domain_shape)
        self.padded_shape = tuple(int(n) for n in padded_shape)

    def __call__(self, x, out=None):
        return self.forward(x)

    def forward(self, x):
        H, W = self.inner_shape
        return self.op(x.reshape(self.padded_shape)[:H, :W])

    def adjoint(self, y):
        H, W = self.inner_shape
        x = self.op.adjoint(y).reshape(H, W)
        out = torch.zeros(self.padded_shape, dtype=x.dtype, device=x.device)
        out[:H, :W] = x
        return out

    def crop(self, x):
        H, W = self.inner_shape
        return x.reshape(self.padded_shape)[:H, :W]

    def autograd(self):
        return self, self.adjoint

    @property
    def domain_shape(self):
        return self.padded_shape

    @property
    def range_shape(self):
        return self.op.range_shape


def wavelet_operator(op, wavelet_name="db2", level=None):
    """(A_w, wav, op_p): A_w = A Psi^-1 on wavelet coefficients of a padded image,
    with Psi exactly orthogonal. Reconstruct with op_p.crop(wav.inverse(w))."""
    import pywt
    from LION.operators import CompositeOp, Wavelet2D

    H, W = op.domain_shape
    if level is None:
        level = pywt.dwt_max_level(min(H, W), pywt.Wavelet(wavelet_name).dec_len)
    m = 2 ** level
    op_p = ZeroPadded(op, (-(-H // m) * m, -(-W // m) * m))
    wav = Wavelet2D(op_p.domain_shape, wavelet_name=wavelet_name, level=level)
    return CompositeOp(wav, op_p), wav, op_p


def patch_spgl1_for_numpy2():
    """spgl1 0.0.3 calls np.isreal(A).all() on a scipy LinearOperator; with numpy 2
    np.isreal returns a plain bool there and SPGL1 fails with
    "'bool' object has no attribute 'all'". Wrap np.isreal so it returns an array
    (identical results otherwise). Does nothing if not needed."""
    if getattr(np.isreal, "_mdf_patched", False):
        return
    if hasattr(np.isreal(object()), "all"):
        return
    _isreal = np.isreal

    def isreal(x):
        return np.asarray(_isreal(x))

    isreal._mdf_patched = True
    np.isreal = isreal


def check_adjoint(op, n=3, seed=0):
    """Relative error of <A x, y> = <x, A^T y> for random x, y (should be ~1e-6 in float32)."""
    g = torch.Generator().manual_seed(seed)
    errs = []
    for _ in range(n):
        x = torch.randn(*op.domain_shape, generator=g).to(op.device)
        y = torch.randn(*op.range_shape, generator=g).to(op.device)
        lhs, rhs = torch.dot(op(x).reshape(-1), y), torch.dot(x.reshape(-1), op.adjoint(y).reshape(-1))
        errs.append(abs(float(lhs - rhs)) / max(abs(float(lhs)), 1e-30))
    return max(errs)