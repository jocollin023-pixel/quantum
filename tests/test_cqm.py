"""Unit tests for the cqm helper package, checked against analytical results from QM-01."""

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from cqm import operators, validation


def _box_energies(n, L=1.0):
    return (np.asarray(n) * np.pi / L) ** 2 / 2.0


@pytest.mark.parametrize("order,bc", [(2, "dirichlet"), (4, "dirichlet_odd")])
def test_kinetic_operator_is_symmetric(order, bc):
    x, h = operators.dirichlet_grid(50, 1.0)
    T = operators.kinetic_energy(50, h, order=order, bc=bc)
    assert validation.is_hermitian(T)


def test_fd2_matches_closed_form():
    N, L = 99, 1.0
    _, h = operators.dirichlet_grid(N, L)
    E = np.sort(spla.eigsh(operators.kinetic_energy(N, h), k=5, sigma=0, which="LM")[0])
    n = np.arange(1, 6)
    closed = 2.0 / h**2 * np.sin(n * np.pi * h / (2 * L)) ** 2
    assert np.allclose(E, closed, rtol=1e-10)


def test_fd4_odd_reflection_matches_closed_form():
    N, L = 99, 1.0
    _, h = operators.dirichlet_grid(N, L)
    T = operators.kinetic_energy(N, h, order=4, bc="dirichlet_odd")
    E = np.sort(spla.eigsh(T, k=5, sigma=0, which="LM")[0])
    kh = np.arange(1, 6) * np.pi * h / L
    closed = 0.5 * (30 - 32 * np.cos(kh) + 2 * np.cos(2 * kh)) / (12 * h**2)
    assert np.allclose(E, closed, rtol=1e-10)


@pytest.mark.parametrize("order,bc,expected", [(2, "dirichlet", 2.0), (4, "dirichlet_odd", 4.0)])
def test_convergence_order(order, bc, expected):
    errs = []
    for q in range(5, 9):
        N = 2**q - 1
        _, h = operators.dirichlet_grid(N, 1.0)
        E1 = spla.eigsh(operators.kinetic_energy(N, h, order=order, bc=bc), k=1, sigma=0, which="LM")[0][0]
        errs.append(abs(E1 - _box_energies(1)) / _box_energies(1))
    assert np.allclose(validation.observed_order(errs)[-2:], expected, atol=0.05)


def test_periodic_spectrum_degeneracy():
    N, L = 64, 1.0
    h = L / N
    E = np.sort(np.linalg.eigvalsh(operators.kinetic_energy(N, h, bc="periodic").toarray()))
    assert abs(E[0]) < 1e-10                     # constant mode
    assert np.isclose(E[1], E[2])                # +k / -k degeneracy
    assert np.isclose(E[1], 2.0 / h**2 * np.sin(np.pi * h / L) ** 2)


def test_validation_helpers():
    x, h = operators.dirichlet_grid(200, 1.0)
    psi = np.sin(3 * np.pi * x)[:, None]
    psi_n = validation.normalize_on_grid(psi, h)
    assert np.isclose(validation.grid_norm(psi_n, h)[0], 1.0)
    assert validation.count_nodes(psi[:, 0]) == 2
    assert np.isclose(validation.richardson(1.0 + 4 * 0.01, 1.0 + 0.01, order=2), 1.0)
