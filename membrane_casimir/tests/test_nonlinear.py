import numpy as np
from casimir.lattice import TriangularLattice
from casimir.nonlinear import NonlinearHelfrich, disc_constraints, ConstrainedHMC
from casimir.solvers.hmc import FourierMass


def test_gradient_fd():
    lat = TriangularLattice(12)
    m = NonlinearHelfrich(lat, kappa=2.0, sigma=0.3, alpha=1.0, sigma_ct=0.5)
    rng = np.random.default_rng(0); h = 0.5 * rng.standard_normal(lat.N); d = rng.standard_normal(lat.N); e = 1e-6
    fd = (m.energy(h + e * d) - m.energy(h - e * d)) / (2 * e)
    assert abs(fd - m.grad(h) @ d) < 1e-6 * max(1, abs(fd))


def test_gaussian_limit():
    lat = TriangularLattice(12); m = NonlinearHelfrich(lat, kappa=3.0)
    h = 1e-4 * np.random.default_rng(1).standard_normal(lat.N)
    assert abs(m.energy(h) / m.gaussian_energy(h) - 1) < 1e-6


def test_constrained_hmc_keeps_discs_rigid():
    lat = TriangularLattice(24); m = NonlinearHelfrich(lat, kappa=5.0, sigma_ct=0.9)
    cons = disc_constraints(lat, [(0, 0), (10, 0)], 2.0)
    hmc = ConstrainedHMC(m, FourierMass(lat, kappa=5.0), cons, eps=0.15, n_leap=5, seed=0)
    h = np.zeros(lat.N)
    for _ in range(20):
        h = hmc.step(h)
    assert np.abs(hmc._B(h)).max() < 1e-10 and hmc.acceptance > 0.5
