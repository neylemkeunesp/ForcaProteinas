import numpy as np
import scipy.sparse as sp

from casimir.lattice import TriangularLattice
from casimir.operators import stiffness
from casimir.constraints import projection
from casimir.solvers.exact import logdet_spd, free_energy


def test_logdet_vs_dense():
    lat = TriangularLattice(10)
    M = stiffness(lat)
    P, _ = projection(lat, [np.zeros(2), 4 * lat.e1], 1.5, "free")
    A = (P.T @ M @ P).toarray()
    assert np.isclose(logdet_spd(sp.csc_matrix(A)), np.linalg.slogdet(A)[1], rtol=1e-10)


def test_kappa_invariance():
    lat = TriangularLattice(24)
    c = np.zeros(2)
    def dF(kappa):
        M = stiffness(lat, kappa)
        F1, _ = free_energy(lat, [c, 6 * lat.e1], 2.0, M=M)
        F2, _ = free_energy(lat, [c, 12 * lat.e1], 2.0, M=M)
        return F1 - F2
    assert np.isclose(dF(1.0), dF(7.3), rtol=1e-9)


def test_translation_invariance():
    """F não depende da posição absoluta do par (PBC)."""
    lat = TriangularLattice(20)
    M = stiffness(lat)
    s = 3 * lat.e1 + 5 * lat.e2
    Fa, _ = free_energy(lat, [np.zeros(2), 7 * lat.e1], 2.0, M=M)
    Fb, _ = free_energy(lat, [s, s + 7 * lat.e1], 2.0, M=M)
    assert np.isclose(Fa, Fb, rtol=1e-12)


def test_mask_size_constant():
    lat = TriangularLattice(30)
    for s in range(5, 15):
        _, n = projection(lat, [np.zeros(2), s * lat.e1], 2.0)
        assert n == [19, 19]
