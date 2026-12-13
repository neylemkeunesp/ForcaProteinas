"""Helfrich não linear completo no gauge de Monge, discretizado na rede triangular (F12).

Por sítio i:  a = Δ_d h,  g = ∇_d h (estêncil de 6 vizinhos),  q = |g|²,  s = √(1+q),
              2H = a/s − g·∇_d q /(2 s³)      [= ∇·(∇h/s), pois ∇s = ∇q/(2s)]
    βE = β A_c Σ_i [ (κ/2) s (2H)² + σ s ]  −  (α/2) Σ_i ln(1+q)      (α: medida g^{α/2})
Até segunda ordem, βE → (κ/2) A_c Σ a² (+ σ A_c Σ q/2): o gaussiano dos motores exatos (σ = 0).
Gradiente analítico por adjuntos dos estênceis (símbolos de Fourier conjugados).
Discos rígidos: restrições lineares B h = 0 (deformações de cada disco) impostas exatamente no HMC
(projeção M-ortogonal do momento, RATTLE para vínculos lineares).
"""
import numpy as np
import scipy.linalg as sla

from .oneloop import symbols


class NonlinearHelfrich:
    def __init__(self, lat, kappa=1.0, sigma=0.0, alpha=0.0, kBT=1.0, sigma_ct=0.0):
        """sigma_ct: contratermo de tensão na forma gaussiana, + A_c (σ_ct/2) Σ h(−Δ_d h), para fixar σ_R."""
        self.lat, self.L = lat, lat.L
        self.kappa, self.sigma, self.alpha, self.beta = kappa, sigma, alpha, 1.0 / kBT
        self.sigma_ct = sigma_ct
        self.sym = symbols(lat)

    def _op(self, key, x, adj=False):
        S = np.conj(self.sym[key]) if adj else self.sym[key]
        return np.fft.ifft2(S * np.fft.fft2(x.reshape(self.L, self.L))).real

    def _fields(self, h):
        a = self._op("a", h); gx = self._op("gx", h); gy = self._op("gy", h)
        q = gx**2 + gy**2; s = np.sqrt(1 + q)
        dqx = self._op("gx", q); dqy = self._op("gy", q)
        w = gx * dqx + gy * dqy
        H2 = a / s - w / (2 * s**3)
        return a, gx, gy, q, s, dqx, dqy, w, H2

    def energy(self, h):
        a, gx, gy, q, s, dqx, dqy, w, H2 = self._fields(h)
        e = self.lat.A_cell * (0.5 * self.kappa * s * H2**2 + self.sigma * s)
        ct = -0.5 * self.sigma_ct * self.lat.A_cell * (h.ravel() @ a.ravel()) if self.sigma_ct else 0.0
        return self.beta * (e.sum() + ct) - 0.5 * self.alpha * np.log1p(q).sum()

    def gaussian_energy(self, h):
        a = self._op("a", h)
        return self.beta * self.lat.A_cell * 0.5 * self.kappa * (a**2).sum()

    def grad(self, h):
        a, gx, gy, q, s, dqx, dqy, w, H2 = self._fields(h)
        k, A = self.kappa, self.lat.A_cell
        de_da = k * H2
        dH_ds = -a / s**2 + 1.5 * w / s**4
        de_ds = 0.5 * k * H2**2 + self.sigma + k * s * H2 * dH_ds
        lam = -k * H2 / (2 * s**2)                         # ∂e/∂w
        de_dq = de_ds / (2 * s) + self._op("gx", lam * gx, adj=True) + self._op("gy", lam * gy, adj=True)
        de_dq = de_dq - (0.5 * self.alpha / self.beta / A) / (1 + q)    # medida
        de_dgx = 2 * gx * de_dq + lam * dqx
        de_dgy = 2 * gy * de_dq + lam * dqy
        g = self._op("a", de_da, adj=True) + self._op("gx", de_dgx, adj=True) + self._op("gy", de_dgy, adj=True)
        if self.sigma_ct:
            g = g - self.sigma_ct * a
        return (self.beta * A * g).ravel()


def disc_constraints(lat, centers_ij, radius):
    """Matriz B (n_vínculos × N, densa por disco) das deformações de cada disco: complemento de {1, x, y}."""
    rows = []
    for ci, cj in centers_ij:
        rr = int(np.ceil(2 * radius)) + 2
        idx, X = [], []
        for i in range(-rr, rr + 1):
            for j in range(-rr, rr + 1):
                x = i * lat.e1 + j * lat.e2
                if np.linalg.norm(x) <= radius + 1e-9:
                    idx.append(((ci + i) % lat.L) * lat.L + (cj + j) % lat.L); X.append(x)
        X = np.array(X); n = len(idx)
        U, _, _ = np.linalg.svd(np.column_stack([np.ones(n), X]), full_matrices=True)
        Q = U[:, 3:]
        for k in range(Q.shape[1]):
            rows.append((np.array(idx), Q[:, k]))
    return rows


class ConstrainedHMC:
    """HMC com massa de Fourier e vínculos lineares exatos B h = 0 (RATTLE linear)."""

    def __init__(self, model, mass, constraints, eps=0.15, n_leap=10, seed=0, jitter=0.2):
        self.model, self.mass = model, mass
        self.eps, self.n_leap, self.jitter = eps, n_leap, jitter
        self.rng = np.random.default_rng(seed)
        N = model.lat.N
        self.cons = constraints
        nc = len(constraints)
        MinvBt = np.empty((N, nc))
        for k, (idx, v) in enumerate(constraints):
            e = np.zeros(N); e[idx] = v
            MinvBt[:, k] = mass.inv(e)
        self.MinvBt = MinvBt
        G = np.array([[MinvBt[idx, l] @ v for l in range(nc)] for idx, v in constraints])   # B M⁻¹ Bᵀ
        self.Gc = sla.cho_factor(0.5 * (G + G.T))
        self.n_acc = self.n_tot = 0

    def _B(self, x):
        return np.array([x[idx] @ v for idx, v in self.cons])

    def project(self, p):
        """p − Bᵀλ com B M⁻¹(p − Bᵀλ) = 0."""
        lam = sla.cho_solve(self.Gc, self._B(self.mass.inv(p)))
        out = p.copy()
        for (idx, v), l in zip(self.cons, lam):
            out[idx] -= l * v
        return out

    def step(self, h):
        eps = self.eps * (1 + self.jitter * (2 * self.rng.random() - 1))
        p = self.project(self.mass.sample(self.rng))
        H0 = self.model.energy(h) + self.mass.kinetic(p)
        x, g = h.copy(), self.model.grad(h)
        p = self.project(p - 0.5 * eps * g)
        for i in range(self.n_leap):
            x = x + eps * self.mass.inv(p)
            g = self.model.grad(x)
            p = self.project(p - (eps if i < self.n_leap - 1 else 0.5 * eps) * g)
        dH = self.model.energy(x) + self.mass.kinetic(p) - H0
        self.n_tot += 1
        self.last_dH = dH
        if dH <= 0 or self.rng.random() < np.exp(-dH):
            self.n_acc += 1
            return x
        return h

    @property
    def acceptance(self):
        return self.n_acc / max(self.n_tot, 1)
