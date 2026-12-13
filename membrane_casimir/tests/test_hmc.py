import numpy as np

from casimir.lattice import TriangularLattice
from casimir.operators import stiffness
from casimir.constraints import rigidity_penalty
from casimir.solvers.hmc import HMC, FourierMass, DenseMass


def test_hmc_fourier_equipartition_L32():
    lat = TriangularLattice(32)
    M = stiffness(lat)
    hmc = HMC(lambda h: 0.5 * h @ (M @ h), lambda h: M @ h, FourierMass(lat), eps=0.15, n_leap=10, seed=1)
    h = np.zeros(lat.N)
    for _ in range(50):
        h = hmc.step(h)
    E = []
    for _ in range(1500):
        h = hmc.step(h); E.append(0.5 * h @ (M @ h))
    E = np.array(E)
    err = E.reshape(30, -1).mean(1).std(ddof=1) / np.sqrt(30)
    assert hmc.acceptance > 0.6
    assert abs(E.mean() - (lat.N - 1) / 2) < 4 * err


def test_penalty_annihilates_rigid_modes():
    lat = TriangularLattice(16)
    C = rigidity_penalty(lat, lat.coords[0], 2.0)
    x, y = lat.min_image(lat.coords[0]).T
    for v in (np.ones(lat.N), x, y):
        assert abs(v @ (C @ v)) < 1e-9 * max(1, v @ v)
