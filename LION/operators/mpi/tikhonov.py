# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : YOUR NAME
# =============================================================================
"""Tikhonov reconstruction for MPI: the MPI operator's default."""

import torch


def tikhonov(y: torch.Tensor, op, lambda_rel: float = 1e-6) -> torch.Tensor:
    """The concentration minimizing ``||S x - y||^2 + lambda ||x||^2``,
    clipped at 0, of the measurements ``y`` (batched or not) of the MPI
    operator ``op`` (``MPISystemMatrixOp``).

    ``lambda = lambda_rel * ||S||_F^2 / N`` (N voxels), the scaling usual in
    MPI. Solved directly on the normal equations (N x N), in float64: fine for
    2D and small 3D grids; for large ones use an iterative solver
    (``LION.classical_algorithms``) with ``op``.
    """
    S = op.system_matrix.to(torch.complex128)
    S = S.reshape(-1, S.shape[-1])  # (channels * frequencies, N)
    n = S.shape[-1]
    gram = (S.conj().T @ S).real
    lam = lambda_rel * torch.trace(gram) / n
    gram = gram + lam * torch.eye(n, dtype=gram.dtype, device=gram.device)
    y_c = torch.view_as_complex(y.to(torch.float64).contiguous())
    y_c = y_c.reshape(*y.shape[:-3], -1)  # (..., channels * frequencies)
    rhs = (y_c @ S.conj()).real  # Re(S^H y), (..., N)
    x = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
    x = x.reshape(*y.shape[:-3], *op.domain_shape)
    return torch.clamp(x, min=0).to(y.dtype)
