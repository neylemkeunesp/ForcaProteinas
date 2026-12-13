"""Ordem ε² exata por Wick (F13), com covariância densa (redes pequenas).

Discretização única para todas as ordens, só com funcionais locais em cada sítio:
    a = Δ_d h,  g = ∇_d h,  Hess = (h_xx, h_xy, h_yy) por segundas diferenças nas 3 direções da rede
    (h_xx + h_yy = a exatamente),  q = |g|²,  P = g·Hess·g,  s = √(1+q)
    2H = a/s − P/s³  (= ∇·(∇h/s)),   βE = (κ/2) A_c Σ_i s (2H)²  + contratermos de tensão (A_c σ_ct/2) Σ_i |g|²
Expansão:  s(2H)² = a² + [−½a²q − 2aP] + [⅜a²q² + 3aPq + P²] + O(h⁸).
Energia livre:  F = F_G + ⟨V⟩ + ⟨H₆⟩ + ⟨H_ct2⟩ − ½⟨V V⟩_c + O(ε³),   V = H₄ + H_ct1.
⟨VV⟩_c = termo de duas linhas Σ_ij M_i M_j [X X + X X] (M = autoenergia + contratermo) + sunset (4 linhas).
"""
import itertools
import numpy as np
import scipy.linalg as sla

from .lattice import NEIGHBORS
from .operators import laplacian_eigenvalues

F6 = ("a", "gx", "gy", "hxx", "hxy", "hyy")


def symbols6(lat):
    L, a0 = lat.L, lat.a0
    t = 2 * np.pi * np.arange(L) / L
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    sym = {"a": laplacian_eigenvalues(L, a0).astype(complex)}
    gx = np.zeros((L, L), complex); gy = np.zeros((L, L), complex)
    for di, dj in NEIGHBORS:
        d = di * lat.e1 + dj * lat.e2; ph = np.exp(1j * (di * t1 + dj * t2))
        gx += d[0] * ph; gy += d[1] * ph
    sym["gx"], sym["gy"] = gx / (3 * a0**2), gy / (3 * a0**2)
    # segundas diferenças D_j h = h(+δ_j) + h(−δ_j) − 2h ≈ (δ_j·∇)² h, j = e1, e2, e2 − e1
    dirs = [((1, 0), lat.e1), ((0, 1), lat.e2), ((-1, 1), lat.e2 - lat.e1)]
    Dj, rows = [], []
    for (di, dj), d in dirs:
        Dj.append(2 * np.cos(di * t1 + dj * t2) - 2)
        rows.append([d[0] ** 2, 2 * d[0] * d[1], d[1] ** 2])
    Minv = np.linalg.inv(np.array(rows)) / a0**2
    for k, name in enumerate(("hxx", "hxy", "hyy")):
        sym[name] = sum(Minv[k, j] * Dj[j] for j in range(3)).astype(complex)
    return sym


# monômios (coef, fatores) de s(2H)² nas ordens 4 e 6
def _P_terms():
    return [(1.0, ("gx", "gx", "hxx")), (2.0, ("gx", "gy", "hxy")), (1.0, ("gy", "gy", "hyy"))]


def _q_terms():
    return [(1.0, ("gx", "gx")), (1.0, ("gy", "gy"))]


def _prod(*groups):
    out = []
    for combo in itertools.product(*groups):
        c = 1.0; f = ()
        for cc, ff in combo:
            c *= cc; f += ff
        out.append((c, f))
    return out


def _collect(terms):
    d = {}
    for c, f in terms:
        k = tuple(sorted(f)); d[k] = d.get(k, 0.0) + c
    return [(c, k) for k, c in d.items() if c != 0]


A_ = [(1.0, ("a",))]
MON4 = _collect([(-0.5 * c, f) for c, f in _prod(A_, A_, _q_terms())] + [(-2 * c, f) for c, f in _prod(A_, _P_terms())])
MON6 = _collect([(0.375 * c, f) for c, f in _prod(A_, A_, _q_terms(), _q_terms())] +
                [(3.0 * c, f) for c, f in _prod(A_, _P_terms(), _q_terms())] +
                [(1.0 * c, f) for c, f in _prod(_P_terms(), _P_terms())])


def _pairings(idx):
    if not idx:
        yield []
        return
    a = idx[0]
    for k in range(1, len(idx)):
        rest = idx[1:k] + idx[k + 1:]
        for p in _pairings(rest):
            yield [(a, idx[k])] + p


def local_wick(mons, c):
    """Σ_mon coef ⟨Π fatores⟩ com covariâncias locais c[(u,v)] (arrays por sítio)."""
    out = 0.0
    for coef, f in mons:
        acc = 0.0
        for pr in _pairings(list(range(len(f)))):
            term = 1.0
            for x, y in pr:
                term = term * c[f[x], f[y]]
            acc = acc + term
        out = out + coef * acc
    return out


def energy_terms(lat, h, sym, kappa=1.0):
    """(E2, E4, E6, Σ|g|²) de uma configuração (para validação por amostragem); unidades k_BT."""
    L = lat.L; hk = np.fft.fft2(h.reshape(L, L))
    f = {u: np.fft.ifft2(sym[u] * hk).real.ravel() for u in F6}
    pref = 0.5 * kappa * lat.A_cell
    ev = lambda mons: pref * sum(c * np.prod([f[x] for x in k], axis=0) for c, k in mons).sum()
    return pref * (f["a"] ** 2).sum(), ev(MON4), ev(MON6), (f["gx"] ** 2 + f["gy"] ** 2).sum()


class TwoLoop:
    """Covariância condicionada densa C (N×N) e as covariâncias X_uv = D_u C D_vᵀ."""

    def __init__(self, lat, kappa=1.0, constraints=None):
        self.lat, self.kappa = lat, kappa
        L, N = lat.L, lat.N
        self.sym = symbols6(lat)
        w = kappa * lat.A_cell * laplacian_eigenvalues(L, lat.a0) ** 2; w[0, 0] = np.inf
        g = np.fft.ifft2(1.0 / w).real.ravel()
        ij = lat.ij
        G = g.reshape(L, L)[(ij[:, 0][:, None] - ij[:, 0][None, :]) % L, (ij[:, 1][:, None] - ij[:, 1][None, :]) % L]
        if constraints:
            P = np.zeros((N, len(constraints)))
            for k, (idx, v) in enumerate(constraints):
                P[idx, k] = v
            GP = G @ P
            G = G - GP @ np.linalg.solve(P.T @ GP, GP.T)
        self.C = 0.5 * (G + G.T)
        self.X = {}
        Y = {v: self._apply(v, self.C) for v in F6}               # D_v C  (C simétrica)
        for i, u in enumerate(F6):
            for v in F6[i:]:
                Xuv = self._apply(u, Y[v].T)                       # D_u (D_v C)ᵀ = D_u C D_vᵀ
                self.X[u, v] = Xuv; self.X[v, u] = Xuv.T
        self.c = {k: np.diag(v).copy() for k, v in self.X.items()}

    def _apply(self, u, M):
        """Aplica D_u a cada coluna de M (N×N)."""
        L, N = self.lat.L, self.lat.N
        Mk = np.fft.fft2(M.T.reshape(N, L, L))
        return np.fft.ifft2(self.sym[u] * Mk).real.reshape(N, N).T

    # ---------- termos ----------
    def first_order(self, sigma_ct=0.0):
        pref = 0.5 * self.kappa * self.lat.A_cell
        H4 = pref * local_wick(MON4, self.c).sum()
        ct = 0.5 * self.lat.A_cell * sigma_ct * (self.c["gx", "gx"] + self.c["gy", "gy"]).sum()
        return H4, ct

    def h6(self):
        return 0.5 * self.kappa * self.lat.A_cell * local_wick(MON6, self.c).sum()

    def selfenergy_kernel(self, sigma_ct=0.0, extra_gg=None):
        """M_i(u,v): parte de V = H₄ + H_ct com uma contração interna (por sítio), pares ordenados."""
        pref = 0.5 * self.kappa * self.lat.A_cell
        M = {}
        for coef, f in MON4:
            for x, y in itertools.combinations(range(4), 2):
                r = [f[k] for k in range(4) if k not in (x, y)]
                key = (r[0], r[1])
                M[key] = M.get(key, 0.0) + pref * coef * self.c[f[x], f[y]]
        for u in ("gx", "gy"):
            M[u, u] = M.get((u, u), 0.0) + 0.5 * self.lat.A_cell * sigma_ct
        N = self.lat.N
        out = {k: np.broadcast_to(v, (N,)).astype(float) for k, v in M.items()}
        if extra_gg is not None:                      # contratermo local por sítio (ex.: γ|n|² nos centros)
            for u in ("gx", "gy"):
                out[u, u] = out[u, u] + extra_gg
        return out

    def two_line(self, sigma_ct=0.0, extra_gg=None):
        M = self.selfenergy_kernel(sigma_ct, extra_gg)
        X = self.X; tot = 0.0
        for (u, v), mi in M.items():
            for (s, t), mj in M.items():
                K = X[u, s] * X[v, t] + X[u, t] * X[v, s]
                tot += mi @ K @ mj
        return tot

    def sunset(self):
        pref = 0.5 * self.kappa * self.lat.A_cell
        X = self.X; tot = 0.0
        for c1, f in MON4:
            for c2, g in MON4:
                acc = 0.0
                for perm in set(itertools.permutations(range(4))):
                    term = X[f[0], g[perm[0]]] * X[f[1], g[perm[1]]] * X[f[2], g[perm[2]]] * X[f[3], g[perm[3]]]
                    acc = acc + term.sum()
                tot += pref**2 * c1 * c2 * acc
        return tot
