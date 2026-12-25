"""Finite-difference operators on uniform 1D grids (derived in QM-01).

All builders return SciPy sparse matrices in CSC format, which is the format
expected by ``scipy.sparse.linalg.eigsh`` in shift-invert mode.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

# Central-difference weights for the second derivative (times h^2), indexed by order.
_SECOND_DERIVATIVE_STENCILS = {
    2: np.array([1.0, -2.0, 1.0]),
    4: np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / 12.0,
}


def dirichlet_grid(N: int, L: float, x0: float = 0.0):
    """Interior points x_j = x0 + j h (j = 1..N) of [x0, x0 + L] and the spacing h = L/(N+1)."""
    h = L / (N + 1)
    return x0 + h * np.arange(1, N + 1), h


def second_derivative(N: int, h: float, order: int = 2, bc: str = "dirichlet") -> sp.csc_matrix:
    """Sparse matrix approximating d^2/dx^2 on N points with spacing h.

    Parameters
    ----------
    order : 2 or 4
        Accuracy order of the central stencil.
    bc : {"dirichlet", "dirichlet_odd", "periodic"}
        ``"dirichlet"``      psi = 0 outside the grid (exact closure for order 2).
        ``"dirichlet_odd"``  psi_{-k} = -psi_k ghost points (odd reflection, as in QM-01);
                             identical to "dirichlet" for order 2.
        ``"periodic"``       ring of N points (requires N > len(stencil)).
    """
    if order not in _SECOND_DERIVATIVE_STENCILS:
        raise ValueError(f"order must be one of {sorted(_SECOND_DERIVATIVE_STENCILS)}")
    w = _SECOND_DERIVATIVE_STENCILS[order]
    half = len(w) // 2
    offsets = np.arange(-half, half + 1)

    if bc == "periodic":
        if N <= len(w):
            raise ValueError("periodic stencil needs N > stencil width")
        diagonals, offs = [], []
        for wk, k in zip(w, offsets):
            diagonals.append(wk * np.ones(N - abs(k)))
            offs.append(k)
            if k != 0:                                  # wrap-around corner entries
                diagonals.append(wk * np.ones(abs(k)))
                offs.append(-np.sign(k) * (N - abs(k)))
        D = sp.diags(diagonals, offs, shape=(N, N), format="lil")
    elif bc in ("dirichlet", "dirichlet_odd"):
        D = sp.diags([wk * np.ones(N - abs(k)) for wk, k in zip(w, offsets)], offsets,
                     shape=(N, N), format="lil")
        if bc == "dirichlet_odd":
            # Array row j holds physical point j+1. The ghost point at physical index -m (m >= 1)
            # is reached with offset -(j+1+m), weight w[half - (j+1+m)], and equals -psi_m
            # (array column m-1). Mirror image at the right wall.
            for j in range(half):
                for m in range(1, half - j):
                    wk = w[half - (j + 1 + m)]
                    D[j, m - 1] -= wk
                    D[N - 1 - j, N - m] -= wk
    else:
        raise ValueError("bc must be 'dirichlet', 'dirichlet_odd' or 'periodic'")
    return (D / h**2).tocsc()


def kinetic_energy(N: int, h: float, hbar: float = 1.0, mass: float = 1.0, **kwargs) -> sp.csc_matrix:
    """Sparse kinetic-energy operator -hbar^2/(2m) d^2/dx^2 (keyword args passed to second_derivative)."""
    return (-(hbar**2) / (2.0 * mass) * second_derivative(N, h, **kwargs)).tocsc()
