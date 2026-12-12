import numpy as np
import scipy.sparse.linalg as spla
import pytest

from casimir.lattice import TriangularLattice
from casimir.operators import laplacian, stiffness, laplacian_eigenvalues, wavevectors


@pytest.fixture
def lat():
    return TriangularLattice(12)


def test_symmetry_and_zero_mode(lat):
    M = stiffness(lat)
    assert abs(M - M.T).max() < 1e-12
    assert np.abs(M @ np.ones(lat.N)).max() < 1e-12


def test_laplacian_continuum_limit():
    """Delta_d aplicado a h = x^2 + y^2 deve dar 4 longe das bordas (Taylor exato para quadráticas)."""
    lat = TriangularLattice(16)
    c = lat.coords[lat.index(8, 8)]
    d = lat.min_image(c)
    h = (d**2).sum(1)
    D = laplacian(lat)
    assert np.isclose((D @ h)[lat.index(8, 8)], 4.0)


def test_spectrum_matches_analytic(lat):
    D = laplacian(lat).toarray()
    num = np.sort(np.linalg.eigvalsh(D))
    ana = np.sort(laplacian_eigenvalues(lat.L).ravel())
    assert np.allclose(num, ana, atol=1e-10)


def test_dispersion_small_k():
    lat = TriangularLattice(64)
    lam = laplacian_eigenvalues(64)
    k = wavevectors(lat)
    m = (k > 0) & (k < 0.3)
    assert np.allclose(lam[m], -k[m] ** 2, rtol=2e-2)
