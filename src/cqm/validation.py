"""Verification helpers used across the course (normalization, Hermiticity, convergence order)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def is_hermitian(H, atol: float = 1e-12) -> bool:
    """True if H equals its conjugate transpose (dense or sparse) to absolute tolerance atol."""
    if sp.issparse(H):
        diff = (H - H.conj().T).tocoo()
        return diff.nnz == 0 or bool(np.max(np.abs(diff.data)) <= atol)
    H = np.asarray(H)
    return bool(np.allclose(H, H.conj().T, atol=atol, rtol=0.0))


def grid_norm(psi: np.ndarray, h: float) -> np.ndarray:
    """Discrete L2 norm sqrt(h * sum |psi_j|^2) along axis 0 (trapezoid rule with zero end values)."""
    return np.sqrt(h * np.sum(np.abs(psi) ** 2, axis=0))


def normalize_on_grid(psi: np.ndarray, h: float) -> np.ndarray:
    """Normalize column vectors so that h * sum |psi_j|^2 = 1."""
    return psi / grid_norm(psi, h)


def observed_order(errors, ratio: float = 2.0) -> np.ndarray:
    """Observed convergence orders p_i = log(e_i / e_{i+1}) / log(ratio) for successive refinements."""
    e = np.asarray(errors, dtype=float)
    return np.log(e[:-1] / e[1:]) / np.log(ratio)


def richardson(coarse, fine, order: int = 2, ratio: float = 2.0):
    """Richardson extrapolation removing the leading error term c h^order (fine grid has h/ratio)."""
    f = ratio**order
    return (f * np.asarray(fine) - np.asarray(coarse)) / (f - 1.0)


def count_nodes(psi: np.ndarray) -> int:
    """Number of sign changes of a real 1D array (zeros are skipped)."""
    s = np.sign(np.asarray(psi, dtype=float))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1]))
