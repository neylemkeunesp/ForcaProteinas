import numpy as np
import pytest
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, single_disc_tilt, h4_direct


@pytest.mark.parametrize("sigma", [0.0, 0.2])
def test_single_disc_tilt_matches_sampling(sigma):
    L = 16; lat = TriangularLattice(L); ol = OneLoop(lat, sigma=sigma)
    res = single_disc_tilt(ol, 2.0, rho=0.0)
    assert res["disc_profile_err"] < 1e-10
    N = lat.N
    G = np.real(np.fft.ifft2(ol.Ghat))
    ij = lat.ij
    Gm = G[(ij[:, 0][:, None] - ij[:, 0][None, :]) % L, (ij[:, 1][:, None] - ij[:, 1][None, :]) % L]
    idx = (ol.d[:, 0].astype(int) % L) * L + (ol.d[:, 1].astype(int) % L)
    P = np.zeros((N, ol.Q.shape[1])); P[idx] = ol.Q
    S = P.T @ Gm @ P
    C = Gm - Gm @ P @ np.linalg.solve(S, P.T @ Gm)
    w, V = np.linalg.eigh((C + C.T) / 2); A = V * np.sqrt(np.clip(w, 0, None))
    mu = Gm @ P @ np.linalg.solve(S, ol.Q.T @ ol.d[:, 2])
    rng = np.random.default_rng(0); h4m = h4_direct(lat, mu, sigma=sigma)[0]; vals = []
    for _ in range(1500):
        phi = A @ rng.standard_normal(N)
        vals.append(0.5 * (h4_direct(lat, mu + phi, sigma=sigma)[0] + h4_direct(lat, phi - mu, sigma=sigma)[0]) - h4_direct(lat, phi, sigma=sigma)[0] - h4m)
    vals = np.array(vals); err = vals.std() / np.sqrt(len(vals))
    assert abs(vals.mean() - res["gamma"]) < 4 * err
