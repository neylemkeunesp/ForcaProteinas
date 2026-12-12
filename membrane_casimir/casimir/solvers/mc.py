"""Monte Carlo para o Hamiltoniano gaussiano discreto H = (kappa A_c / 2) sum_i (Delta_d h)_i^2.

Metropolis local (Numba). Mantém o campo lap = Delta_d h atualizado incrementalmente.
Também fornece um amostrador exato em Fourier (modos independentes) para a membrana livre.
"""
import numpy as np
from numba import njit

from ..operators import laplacian_eigenvalues


@njit(cache=True)
def _sweeps(h, lap, nb, n_sweeps, step, pref, beta_kA, seed, sample_every, energies):
    np.random.seed(seed)
    N = h.shape[0]
    acc = 0
    k = 0
    for sweep in range(n_sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            d = step * (2.0 * np.random.random() - 1.0)
            li = lap[i]
            dE = (li - 6.0 * pref * d) ** 2 - li * li
            for a in range(6):
                lj = lap[nb[i, a]]
                dE += (lj + pref * d) ** 2 - lj * lj
            dE *= 0.5 * beta_kA
            if dE <= 0.0 or np.random.random() < np.exp(-dE):
                h[i] += d
                lap[i] -= 6.0 * pref * d
                for a in range(6):
                    lap[nb[i, a]] += pref * d
                acc += 1
        if (sweep + 1) % sample_every == 0 and k < energies.shape[0]:
            s = 0.0
            for i in range(N):
                s += lap[i] * lap[i]
            energies[k] = 0.5 * beta_kA * s   # beta H
            k += 1
    return acc / (n_sweeps * N)


class LocalMetropolis:
    def __init__(self, lat, kappa=1.0, kBT=1.0, step=None, seed=0):
        self.lat, self.kappa, self.kBT = lat, kappa, kBT
        self.nb = lat.neighbor_table().astype(np.int64)
        self.pref = 2.0 / (3.0 * lat.a0**2)
        self.beta_kA = kappa * lat.A_cell / kBT
        # passo ~ desvio local: M_ii = kappa A (36 + 6) pref^2
        self.step = step if step is not None else 2.0 / np.sqrt(self.beta_kA * 42 * self.pref**2)
        self.h = np.zeros(lat.N)
        self.lap = np.zeros(lat.N)
        self.seed = seed

    def run(self, n_sweeps, sample_every=1):
        E = np.zeros(n_sweeps // sample_every)
        acc = _sweeps(self.h, self.lap, self.nb, n_sweeps, self.step, self.pref,
                      self.beta_kA, self.seed, sample_every, E)
        self.seed += 1
        return E, acc


def fourier_sample(lat, n_samples, kappa=1.0, kBT=1.0, rng=None):
    """Amostras exatas de h (modo zero fixado em 0). Retorna array (n_samples, L, L)."""
    rng = np.random.default_rng(rng)
    L = lat.L
    lam = laplacian_eigenvalues(L, lat.a0)
    w = kappa * lat.A_cell * lam**2
    w[0, 0] = np.inf
    z = rng.standard_normal((n_samples, L, L))
    zk = np.fft.fft2(z, norm="ortho")          # ruído branco complexo com simetria hermitiana
    hk = zk * np.sqrt(kBT / w)
    return np.fft.ifft2(hk, norm="ortho").real
