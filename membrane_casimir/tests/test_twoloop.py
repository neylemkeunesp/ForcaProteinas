import numpy as np
from casimir.lattice import TriangularLattice
from casimir.twoloop import TwoLoop, energy_terms
from casimir.nonlinear import disc_constraints


def test_second_order_matches_sampling():
    L = 8; lat = TriangularLattice(L); sct = 0.7
    tl = TwoLoop(lat, constraints=disc_constraints(lat, [(0, 0)], 1.2))
    H4, ct = tl.first_order(sct); h6 = tl.h6(); var = tl.two_line(sct) + tl.sunset()
    w, U = np.linalg.eigh(tl.C); A = U * np.sqrt(np.clip(w, 0, None))
    rng = np.random.default_rng(0); V, E6 = [], []
    for _ in range(20000):
        h = A @ rng.standard_normal(lat.N); _, e4, e6, gg = energy_terms(lat, h, tl.sym)
        V.append(e4 + 0.5 * lat.A_cell * sct * gg); E6.append(e6)
    V, E6 = np.array(V), np.array(E6); n = len(V)
    assert abs(V.mean() - (H4 + ct)) < 4 * V.std() / np.sqrt(n)
    assert abs(E6.mean() - h6) < 4 * E6.std() / np.sqrt(n)
    k4 = np.mean((V - V.mean()) ** 4) / V.var() ** 2
    assert abs(V.var() - var) < 4 * V.var() * np.sqrt((k4 - 1) / n)
