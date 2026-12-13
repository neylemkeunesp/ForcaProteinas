import numpy as np

from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, h4_direct, symbols
from casimir.solvers.mc import fourier_sample


def test_gradient_symbol_exact_on_linear_field():
    lat = TriangularLattice(64)
    s = symbols(lat)
    # símbolo do gradiente ~ i k para k pequeno
    t = 2 * np.pi / 64
    k = np.linalg.solve(np.column_stack([lat.e1, lat.e2]).T, [t, 0.0])
    assert np.isclose(s["gx"][1, 0], 1j * k[0], rtol=0.005)
    assert np.isclose(s["a"][1, 0].real, -k @ k, rtol=0.005)


def test_wick_matches_exact_sampling():
    lat = TriangularLattice(16)
    ol = OneLoop(lat)
    ol.prepare(2.0)
    s = 5
    H4_w, gg_w = ol.free_energy_correction(s)
    # amostragem exata condicionada: h_R = h − G Q̃ S⁻¹ Q̃ᵀ h
    L = lat.L
    d, Q = ol.d, ol.Q
    n, m1 = len(d), ol.m1
    Qt = np.zeros((lat.N, 2 * m1))
    idx1 = (d[:, 0].astype(int) % L) * L + (d[:, 1].astype(int) % L)
    idx2 = ((d[:, 0].astype(int) + s) % L) * L + (d[:, 1].astype(int) % L)
    Qt[idx1, :m1] = Q; Qt[idx2, m1:] = Q
    G = np.fft.ifft2(ol.Ghat).real.ravel()
    ii, jj = lat.ij[:, 0], lat.ij[:, 1]
    Gm = G[((ii[:, None] - ii[None]) % L) * L + (jj[:, None] - jj[None]) % L]
    GQ = Gm @ Qt
    S = Qt.T @ GQ
    P = GQ @ np.linalg.solve(S, Qt.T)
    hs = fourier_sample(lat, 20000, rng=3).reshape(20000, -1)
    hs = hs - hs @ P.T
    vals = np.array([h4_direct(lat, h) for h in hs])
    for k, w in ((0, H4_w), (1, gg_w)):
        assert abs(vals[:, k].mean() - w) < 4 * vals[:, k].std() / np.sqrt(len(vals))
