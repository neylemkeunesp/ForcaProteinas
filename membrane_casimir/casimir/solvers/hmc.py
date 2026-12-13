"""Hybrid Monte Carlo com matriz de massa (pré-condicionamento).

H(h) arbitrário (energia e gradiente fornecidos); momento p ~ N(0, Mm), energia cinética ½ pᵀ Mm⁻¹ p.
Com Mm igual à Hessiana gaussiana, todos os modos oscilam com frequência 1: o tempo de trajetória
~π/2 descorrelaciona tudo, eliminando o critical slowing down τ ∝ L⁴ do Metropolis local.

Massas disponíveis:
  FourierMass(lat, kappa, m0) : diagonal em Fourier, w_k = κ A_c λ_k² + m0 (membrana livre); k = 0 recebe 1.
  DenseMass(A)                : Cholesky densa de uma matriz SPD (N pequeno / validação).
"""
import numpy as np
import scipy.linalg as sla

from ..operators import laplacian_eigenvalues


class FourierMass:
    def __init__(self, lat, kappa=1.0, m0=0.0):
        self.L = lat.L
        w = kappa * lat.A_cell * laplacian_eigenvalues(lat.L, lat.a0) ** 2 + m0
        w[0, 0] = 1.0
        self.w = w

    def sample(self, rng):
        z = np.fft.fft2(rng.standard_normal((self.L, self.L)), norm="ortho")
        return np.fft.ifft2(z * np.sqrt(self.w), norm="ortho").real.ravel()

    def inv(self, p):
        pk = np.fft.fft2(p.reshape(self.L, self.L), norm="ortho")
        return np.fft.ifft2(pk / self.w, norm="ortho").real.ravel()

    def kinetic(self, p):
        return 0.5 * p @ self.inv(p)


class DenseMass:
    def __init__(self, A):
        A = np.asarray(A.toarray() if hasattr(A, "toarray") else A)
        self.c = sla.cho_factor(A, lower=True)
        self.Lc = np.tril(self.c[0])

    def sample(self, rng):
        return self.Lc @ rng.standard_normal(self.Lc.shape[0])

    def inv(self, p):
        return sla.cho_solve(self.c, p)

    def kinetic(self, p):
        return 0.5 * p @ self.inv(p)


class HMC:
    def __init__(self, energy, grad, mass, eps=0.15, n_leap=10, seed=0, jitter=0.2):
        # erro de energia do leapfrog ~ N eps^4: use eps ~ N^{-1/4} e eps*n_leap ~ pi/2
        self.energy, self.grad, self.mass = energy, grad, mass
        self.eps, self.n_leap, self.jitter = eps, n_leap, jitter
        self.rng = np.random.default_rng(seed)
        self.n_acc = self.n_tot = 0

    def step(self, h):
        eps = self.eps * (1 + self.jitter * (2 * self.rng.random() - 1))
        p = self.mass.sample(self.rng)
        H0 = self.energy(h) + self.mass.kinetic(p)
        x, g = h.copy(), self.grad(h)
        p = p - 0.5 * eps * g
        for i in range(self.n_leap):
            x = x + eps * self.mass.inv(p)
            g = self.grad(x)
            if i < self.n_leap - 1:
                p = p - eps * g
        p = p - 0.5 * eps * g
        dH = self.energy(x) + self.mass.kinetic(p) - H0
        self.n_tot += 1
        if dH <= 0 or self.rng.random() < np.exp(-dH):
            self.n_acc += 1
            return x
        return h

    @property
    def acceptance(self):
        return self.n_acc / max(self.n_tot, 1)
