import numpy as np

from casimir.lattice import TriangularLattice
from casimir.solvers.mc import LocalMetropolis, fourier_sample
from casimir.operators import stiffness


def test_equipartition_local_mc():
    lat = TriangularLattice(8)
    mc = LocalMetropolis(lat, seed=1)
    mc.run(2000)
    E, acc = mc.run(40000, sample_every=10)
    target = (lat.N - 1) / 2
    err = E.std() / np.sqrt(len(E) / 20)   # ~ tempo de correlação conservador
    assert 0.3 < acc < 0.7
    assert abs(E.mean() - target) < 4 * err + 0.01 * target


def test_fourier_sampler_energy():
    lat = TriangularLattice(16)
    M = stiffness(lat)
    h = fourier_sample(lat, 4000, rng=0).reshape(4000, -1)
    E = 0.5 * np.einsum("si,si->s", h, (M @ h.T).T)
    assert abs(E.mean() - (lat.N - 1) / 2) < 4 * E.std() / np.sqrt(4000)
