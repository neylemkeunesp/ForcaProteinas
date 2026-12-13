"""Correção não linear de Helfrich a primeira ordem em ε = k_BT/κ (um laço), exata via Wick.

Monge gauge, σ = 0:  H = (κ/2) ∫ √g (2H)²,  2H = ∇·(∇h/√g),  g = 1 + |∇h|².
Até quarta ordem em h:
    H = H_G + H_4,   H_G = (κ/2) ∫ (∇²h)²,
    H_4 = (κ/2) ∫ [ ½ (∇²h)² |∇h|²  +  ∇(∇²h)·∇h |∇h|² ]     (integração por partes do termo cruzado)
Medida: ∏ g_i^{α/2} dh_i  =>  β H_eff ⊃ −(α/2) Σ_i ln g_i ≈ −(α/2) Σ_i |∇h_i|².

Primeira ordem:  F_NL(R) = F_G(R) + ⟨H_4⟩_R − (α/2) k_BT Σ_i ⟨|∇h_i|²⟩_R + O(ε²),
com ⟨·⟩_R a média gaussiana condicionada aos discos rígidos.

Discretização (rede triangular): a = Δ_d h, g = ∇_d h = (1/3a0²) Σ_j δ_j h_j, t = ∇_d(Δ_d h).
Wick por sítio:  ⟨a²|g|²⟩ = ⟨aa⟩⟨g·g⟩ + 2 Σ_b ⟨a g_b⟩²;
                 ⟨(t·g)|g|²⟩ = Σ_ab [⟨t_a g_a⟩⟨g_b g_b⟩ + 2 ⟨t_a g_b⟩⟨g_a g_b⟩].

Covariância condicionada: G_R = G − G Q̃ S⁻¹ Q̃ᵀ G, S = Q̃ᵀ G Q̃ (Q̃: direções não rígidas nos discos).
Para funcionais lineares D_a, D_b:  Cov_R(D_a h_i, D_b h_i) = c⁰_ab − [W_a S⁻¹ W_bᵀ]_ii, W_a = D_a G Q̃.
O termo uniforme c⁰ não depende de R; só a correção entra em V(R).
"""
import numpy as np
import scipy.linalg as sla

from .lattice import NEIGHBORS
from .operators import laplacian_eigenvalues

FUNCS = ("a", "gx", "gy", "tx", "ty")


def symbols(lat):
    """Símbolos de Fourier (L×L, complexos) dos funcionais lineares, convenção fft2 sobre (i, j)."""
    L, a0 = lat.L, lat.a0
    t = 2 * np.pi * np.arange(L) / L
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    lap = laplacian_eigenvalues(L, a0).astype(complex)
    gx = np.zeros((L, L), complex); gy = np.zeros((L, L), complex)
    for di, dj in NEIGHBORS:
        d = di * lat.e1 + dj * lat.e2
        ph = np.exp(1j * (di * t1 + dj * t2))       # (D h)_i = Σ_j c_j h_{i+δj}  ->  símbolo Σ c_j e^{i k·δ_j}
        gx += d[0] * ph; gy += d[1] * ph
    gx /= 3 * a0**2; gy /= 3 * a0**2
    return dict(a=lap, gx=gx, gy=gy, tx=gx * lap, ty=gy * lap)


class OneLoop:
    def __init__(self, lat, kappa=1.0, kBT=1.0, sigma=0.0):
        self.lat = lat
        self.kappa, self.kBT, self.sigma = kappa, kBT, sigma
        self.s4 = sigma / (4 * kappa)                # termo de tensão: −(σ/8)|∇h|⁴ = (κ/2)·(−s4)|∇h|⁴
        L = lat.L
        lam = laplacian_eigenvalues(L, lat.a0)
        w = lat.A_cell * (kappa * lam**2 - sigma * lam)
        w[0, 0] = np.inf
        self.Ghat = kBT / w                          # autovalores de G (real, par)
        self.sym = symbols(lat)
        g = np.fft.ifft2(self.Ghat).real
        self.g = g - g[0, 0]

    def uniform_cov(self):
        N = self.lat.N
        c = {}
        for a in FUNCS:
            for b in FUNCS:
                c[a, b] = float(np.sum(self.sym[a] * np.conj(self.sym[b]) * self.Ghat).real / N)
        return c

    def _disc(self, radius):
        lat = self.lat
        rr = int(np.ceil(2 * radius / lat.a0)) + 2
        pts = []
        for i in range(-rr, rr + 1):
            for j in range(-rr, rr + 1):
                x = i * lat.e1 + j * lat.e2
                if np.linalg.norm(x) <= radius + 1e-9:
                    pts.append((i, j, x[0], x[1]))
        return np.array(pts)

    def prepare(self, radius, bc="free"):
        """Colunas W_a para o disco 1 na origem: W_a[:, k] = D_a G q_k (campo L×L)."""
        lat, L = self.lat, self.lat.L
        d = self._disc(radius)
        n = len(d)
        B = np.column_stack([np.ones(n), d[:, 2], d[:, 3]]) if bc == "free" else np.ones((n, 1))
        U, _, _ = np.linalg.svd(B, full_matrices=True)
        Q = U[:, B.shape[1]:]                        # n × m1
        m1 = Q.shape[1]
        ii, jj = d[:, 0].astype(int) % L, d[:, 1].astype(int) % L
        self.W1 = {a: np.empty((L * L, m1)) for a in FUNCS}
        for k0 in range(0, m1, 32):                   # em blocos de colunas para limitar a memória
            k1 = min(k0 + 32, m1)
            q = np.zeros((k1 - k0, L, L))
            for k in range(k0, k1):
                np.add.at(q[k - k0], (ii, jj), Q[:, k])
            qh = np.fft.fft2(q) * self.Ghat
            for a in FUNCS:
                self.W1[a][:, k0:k1] = np.fft.ifft2(self.sym[a] * qh).real.reshape(k1 - k0, -1).T
            del q, qh
        # S11 = Qᵀ G Q no disco
        di = d[:, 0][:, None] - d[:, 0][None, :]; dj = d[:, 1][:, None] - d[:, 1][None, :]
        self.d, self.Q, self.m1 = d, Q, m1
        self.S11 = Q.T @ self.g[di.astype(int) % L, dj.astype(int) % L] @ Q
        self._didj = (di, dj)
        return n

    def correction_cov(self, s, direction="e1"):
        """Correção −[W_a S⁻¹ W_bᵀ]_ii (campos de comprimento N) para o par de discos em 0 e s·passo."""
        lat, L = self.lat, self.lat.L
        si, sj = (s, 0) if direction == "e1" else (s, s)
        di, dj = self._didj
        S12 = self.Q.T @ self.g[(di + si).astype(int) % L, (dj + sj).astype(int) % L] @ self.Q
        S = np.block([[self.S11, S12], [S12.T, self.S11]])
        cf = sla.cho_factor(S)
        Y = {}
        for a in FUNCS:
            W2 = np.roll(self.W1[a].T.reshape(self.m1, L, L), (si, sj), axis=(1, 2)).reshape(self.m1, -1).T
            W = np.hstack([self.W1[a], W2])
            Y[a] = W
        # [W_a S⁻¹ W_bᵀ]_ii = Σ_k W_a[i,k] (S⁻¹ W_bᵀ)[k,i]
        Z = {a: sla.cho_solve(cf, Y[a].T) for a in FUNCS}
        return {(a, b): -np.einsum("ik,ki->i", Y[a], Z[b]) for a in FUNCS for b in FUNCS}

    @staticmethod
    def wick(c, s4=0.0):
        """Densidade por sítio de ⟨½ a²|g|² + (t·g)|g|² − s4 |g|⁴⟩ e de ⟨|g|²⟩, dadas as covariâncias c[(x,y)].
        s4 = σ/(4κ) vem da expansão de σ√g até quarta ordem."""
        gg = c["gx", "gx"] + c["gy", "gy"]
        T1 = 0.5 * (c["a", "a"] * gg + 2 * (c["a", "gx"] ** 2 + c["a", "gy"] ** 2))
        tg = c["tx", "gx"] + c["ty", "gy"]
        T2 = tg * gg + 2 * sum(c[t, g1] * c[g2, g1b] for t, g2 in (("tx", "gx"), ("ty", "gy"))
                               for g1, g1b in (("gx", "gx"), ("gy", "gy")))
        if s4:
            cxx, cyy, cxy = c["gx", "gx"], c["gy", "gy"], c["gx", "gy"]
            T1 = T1 - s4 * (3 * cxx**2 + 3 * cyy**2 + 2 * (cxx * cyy + 2 * cxy**2))
        return T1 + T2, gg

    PAIRS = (("a", "a"), ("a", "gx"), ("a", "gy"), ("gx", "gx"), ("gy", "gy"), ("gx", "gy"),
             ("tx", "gx"), ("ty", "gy"), ("tx", "gy"), ("ty", "gx"))

    def correction_cov_chunked(self, s, direction="e1", chunk=16384):
        """Como correction_cov, mas por blocos de sítios e só para os pares usados em wick(); memória O(chunk·m)."""
        lat, L = self.lat, self.lat.L
        si, sj = (s, 0) if direction == "e1" else (s, s)
        di, dj = self._didj
        S12 = self.Q.T @ self.g[(di + si).astype(int) % L, (dj + sj).astype(int) % L] @ self.Q
        S = np.block([[self.S11, S12], [S12.T, self.S11]])
        Sinv = sla.cho_solve(sla.cho_factor(S), np.eye(S.shape[0]))
        p, q = lat.ij[:, 0], lat.ij[:, 1]
        src2 = ((p - si) % L) * L + (q - sj) % L          # W2[i] = W1[src2[i]]
        res = {pr: np.empty(lat.N) for pr in self.PAIRS}
        for i0 in range(0, lat.N, chunk):
            sl = slice(i0, min(i0 + chunk, lat.N))
            W = {a: np.hstack([self.W1[a][sl], self.W1[a][src2[sl]]]) for a in FUNCS}
            U = {a: W[a] @ Sinv for a in ("a", "gx", "gy", "tx", "ty")}
            for a, b in self.PAIRS:
                res[a, b][sl] = -np.einsum("ik,ik->i", U[a], W[b])
        out = {}
        for (a, b), v in res.items():
            out[a, b] = v; out[b, a] = v
        return out

    def free_energy_correction(self, s, direction="e1"):
        """(⟨H_4⟩_R, Σ⟨|∇h|²⟩_R) em unidades de k_BT; dependência em R completa (inclui termo uniforme)."""
        c0 = self.uniform_cov()
        dc = self.correction_cov_chunked(s, direction)
        c = {k: c0[k] + dc[k] for k in dc}
        dens, gg = self.wick(c, self.s4)
        H4 = 0.5 * self.kappa * self.lat.A_cell * dens.sum() / self.kBT
        self.last_gg_density = gg                     # ⟨|∇h_i|²⟩_R por sítio (para contratermos de borda)
        return H4, gg.sum()

    def tilt_variance(self, s, direction="e1"):
        """⟨|n_1|²⟩ + ⟨|n_2|²⟩: dentro do disco rígido ∇h = n, então basta ⟨|∇h|²⟩ nos centros.
        Usa a densidade da última chamada de free_energy_correction(s)."""
        L = self.lat.L
        si, sj = (s, 0) if direction == "e1" else (s, s)
        g = self.last_gg_density
        return g[0] + g[(si % L) * L + (sj % L)]


def h4_direct(lat, h, kappa=1.0, sigma=0.0):
    """H_4 discreto avaliado numa configuração h (para validação por amostragem)."""
    sym = symbols(lat)
    hk = np.fft.fft2(h.reshape(lat.L, lat.L))
    f = {a: np.fft.ifft2(sym[a] * hk).real for a in FUNCS}
    gg = f["gx"] ** 2 + f["gy"] ** 2
    dens = 0.5 * f["a"] ** 2 * gg + (f["tx"] * f["gx"] + f["ty"] * f["gy"]) * gg - sigma / (4 * kappa) * gg**2
    return 0.5 * kappa * lat.A_cell * dens.sum(), gg.sum()


def _wick_grad(c0, s4=0.0):
    """∂f/∂c em c0 para a densidade f = wick(c)[0] (f é quadrática em c: diferença central exata)."""
    keys = list(c0)
    base = {k: np.float64(v) for k, v in c0.items()}
    grad = {}
    for k in keys:
        cp = dict(base); cm = dict(base)
        cp[k] = base[k] + 1.0; cm[k] = base[k] - 1.0
        # mantém a simetria c[a,b] = c[b,a]
        if (k[1], k[0]) in cp and k[1] != k[0]:
            cp[k[1], k[0]] = cp[k]; cm[k[1], k[0]] = cm[k]
        grad[k] = 0.5 * (OneLoop.wick(cp, s4)[0] - OneLoop.wick(cm, s4)[0])
    return grad


def decompose(ol, s, ell=3.0, direction="e1", extra_ells=()):
    """Decompõe ⟨H₄⟩_R − (termo uniforme) = Lin + Quad, com
         Lin  = Σ_i ∇f(c0)·δc(i)      (= ⟨H₂,ef⟩_R: autoenergia da membrana livre, tensão ρ incluída)
         Quad = Σ_i f₂(δc(i))          (quadrático em δc: auto-interação de cada disco + interferência)
       e Quad dividido em 'borda' (sítios a distância ≤ r + ell de algum centro) e 'longe'.
       Retorna dict em unidades de k_BT, mais Σ⟨|∇h|²⟩ e ⟨|n|²⟩ dos discos."""
    lat, L = ol.lat, ol.lat.L
    c0 = ol.uniform_cov()
    dc = ol.correction_cov_chunked(s, direction)
    c = {k: c0[k] + dc[k] for k in dc}
    f_full, gg = OneLoop.wick(c, ol.s4)
    f0 = OneLoop.wick(c0, ol.s4)[0]
    pairs = [k for k in dc if k[0] <= k[1]] if False else list(dc)
    # gradiente: soma sobre chaves ordenadas (a,b) e (b,a) separadamente, como em wick()
    g = _wick_grad({k: c0[k] for k in dc}, ol.s4)
    lin = sum(g[k] * dc[k] for k in dc if (k[1], k[0]) == k or k <= (k[1], k[0]))
    quad = f_full - f0 - lin
    pref = 0.5 * ol.kappa * lat.A_cell / ol.kBT
    si, sj = (s, 0) if direction == "e1" else (s, s)
    r = float(np.max(np.hypot(ol.d[:, 2], ol.d[:, 3])))
    d1 = np.linalg.norm(lat.min_image(np.zeros(2)), axis=1)
    d2 = np.linalg.norm(lat.min_image(si * lat.e1 + sj * lat.e2), axis=1)
    edge = (d1 <= r + ell) | (d2 <= r + ell)
    ol.last_gg_density = gg
    out = dict(lin=pref * lin.sum(), quad_edge=pref * quad[edge].sum(), quad_far=pref * quad[~edge].sum(),
               total=pref * (f_full - f0).sum(), gg=gg.sum(), tilt=ol.tilt_variance(s, direction))
    for e in extra_ells:   # parte "longe" para outras larguras de borda
        out[f"quad_far_ell{e:g}"] = pref * quad[(d1 > r + e) & (d2 > r + e)].sum()
    return out


# ----------------------------------------------------------------------------------------------
# F7 — condição de renormalização do disco isolado: módulo de inclinação induzido a um laço
# ----------------------------------------------------------------------------------------------
# Monômios da densidade f(u) = ½ a²|g|² + (t·g)|g|²  (coeficiente, (u1,u2,u3,u4))
MONOMIALS = ((0.5, ("a", "a", "gx", "gx")), (0.5, ("a", "a", "gy", "gy")),
             (1.0, ("tx", "gx", "gx", "gx")), (1.0, ("tx", "gx", "gy", "gy")),
             (1.0, ("ty", "gy", "gx", "gx")), (1.0, ("ty", "gy", "gy", "gy")))
_PAIRINGS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1))


def mean_quadratic(m, c, s4=0.0):
    """Parte de ⟨f(m+φ)⟩ quadrática na média m (por sítio): Σ_monômios Σ_pares m_p m_q C_rs."""
    out = 0.0
    mons = MONOMIALS + ((-s4, ("gx", "gx", "gx", "gx")), (-2 * s4, ("gx", "gx", "gy", "gy")),
                        (-s4, ("gy", "gy", "gy", "gy"))) if s4 else MONOMIALS
    for coef, u in mons:
        for p, q, r, s in _PAIRINGS:
            out = out + coef * m[u[p]] * m[u[q]] * c[u[r], u[s]]
    return out


def single_disc_tilt(ol, radius, rho, chunk=16384):
    """Disco isolado na origem com inclinação imposta n = x̂ (altura livre; deformações nulas).
    Retorna dict com
      gamma_bulk : pref Σ_i Σ_ab ∂f/∂c_ab(c0) m_a m_b − ρ Σ|∇μ|²   (autoenergia menos a tensão)
      gamma_edge : pref Σ_i [mean_quadratic(m, c0+δc) − mean_quadratic(m, c0)]   (parte presa ao disco)
      gamma      : soma = ΔΓ(n)/|n|², coeficiente do contratermo γ|n|² que anula o módulo de inclinação
      K_G        : rigidez gaussiana da inclinação (rede/caixa), ½K_G|n|² = ½ μᵀMμ
    """
    lat, L = ol.lat, ol.lat.L
    n = ol.prepare(radius, bc="tilt_fixed")          # Q ⊥ {1}: inclinação e deformações fixas
    d, Q = ol.d, ol.Q
    S11 = ol.S11
    cf = sla.cho_factor(S11)
    v = cf and sla.cho_solve(cf, Q.T @ d[:, 2])       # S⁻¹ Qᵀ x
    m = {a: ol.W1[a] @ v for a in FUNCS}             # médias dos funcionais (campos de N sítios)
    Sinv = sla.cho_solve(cf, np.eye(S11.shape[0]))
    c0 = ol.uniform_cov()
    dc = {}
    for a, b in OneLoop.PAIRS:
        res = np.empty(lat.N)
        for i0 in range(0, lat.N, chunk):
            sl = slice(i0, min(i0 + chunk, lat.N))
            res[sl] = -np.einsum("ik,ik->i", ol.W1[a][sl] @ Sinv, ol.W1[b][sl])
        dc[a, b] = res; dc[b, a] = res
    c = {k: c0[k] + dc[k] for k in dc}
    c0f = {k: c0[k] for k in dc}
    pref = 0.5 * ol.kappa * lat.A_cell / ol.kBT
    q0 = mean_quadratic(m, c0f, ol.s4)
    q1 = mean_quadratic(m, c, ol.s4)
    gg_m = m["gx"] ** 2 + m["gy"] ** 2
    # campo médio: μ = G Q S⁻¹ Qᵀ x  -> energia gaussiana ½ μᵀ M μ = ½ xᵀQ S⁻¹ Qᵀx · k_BT (S = QᵀGQ, G = k_BT M⁺)
    KG = float((Q.T @ d[:, 2]) @ v) / ol.kBT
    mu_disc = (ol.g[ol._didj[0].astype(int) % L, ol._didj[1].astype(int) % L] @ Q) @ v
    out = dict(n_sites=n, gamma_bulk=pref * q0.sum() - rho * gg_m.sum(), gamma_edge=pref * (q1 - q0).sum(),
               selfenergy_total=pref * q0.sum(), tension_part=rho * gg_m.sum(), K_G=KG,
               disc_profile_err=float(np.ptp(mu_disc - d[:, 2])))
    out["gamma"] = out["gamma_bulk"] + out["gamma_edge"]
    ol.last_mean = m
    return out


def _orth_complement_of_ones(n):
    U, _, _ = np.linalg.svd(np.ones((n, 1)), full_matrices=True)
    return U[:, 1:]


def tilt_in_annulus(ol, radius, rho_out=None, width=2.5, rho=0.0, chunk=8192):
    """Disco de raio `radius` com inclinação n = x̂ imposta, dentro de uma coroa cuja borda externa é um anel
    plano engastado: sítios com rho_out ≤ |x| ≤ rho_out + width têm alturas iguais (constante livre, inclinação
    nula). Com width ≥ 2 a⁰, o anel desacopla interior e exterior (o estêncil de Δ_d² tem alcance 2), e o
    resultado não depende de L. rho_out=None: sem anel (caso periódico, igual a single_disc_tilt).
    Retorna gamma (= ΔΓ/|n|²), as partes bulk/edge, K_G e a densidade radial do coeficiente de |n|²."""
    lat, L = ol.lat, ol.lat.L
    rmax = radius if rho_out is None else rho_out + width
    pts = ol._disc(rmax)
    rr = np.hypot(pts[:, 2], pts[:, 3])
    disc = pts[rr <= radius + 1e-9]
    blocks_pts, blocks_Q = [disc], [_orth_complement_of_ones(len(disc))]
    if rho_out is not None:
        assert 2 * (rho_out + width) + 4 < L, "caixa pequena demais para a coroa"
        ring = pts[(rr >= rho_out - 1e-9) & (rr <= rho_out + width + 1e-9)]
        blocks_pts.append(ring); blocks_Q.append(_orth_complement_of_ones(len(ring)))
    P = np.vstack(blocks_pts)
    Q = sla.block_diag(*blocks_Q)
    vals = np.concatenate([blocks_Q[0].T @ disc[:, 2]] + ([np.zeros(blocks_Q[1].shape[1])] if rho_out else []))
    ii, jj = P[:, 0].astype(int) % L, P[:, 1].astype(int) % L
    m_tot = Q.shape[1]
    W = {a: np.empty((lat.N, m_tot)) for a in FUNCS}
    for k0 in range(0, m_tot, 32):
        k1 = min(k0 + 32, m_tot)
        q = np.zeros((k1 - k0, L, L))
        for k in range(k0, k1):
            np.add.at(q[k - k0], (ii, jj), Q[:, k])
        qh = np.fft.fft2(q) * ol.Ghat
        for a in FUNCS:
            W[a][:, k0:k1] = np.fft.ifft2(ol.sym[a] * qh).real.reshape(k1 - k0, -1).T
    di = P[:, 0][:, None] - P[:, 0][None, :]; dj = P[:, 1][:, None] - P[:, 1][None, :]
    S = Q.T @ ol.g[di.astype(int) % L, dj.astype(int) % L] @ Q
    cf = sla.cho_factor(S)
    v = sla.cho_solve(cf, vals)
    m = {a: W[a] @ v for a in FUNCS}
    Sinv = sla.cho_solve(cf, np.eye(m_tot))
    c0 = ol.uniform_cov()
    dc = {}
    for a, b in OneLoop.PAIRS:
        res = np.empty(lat.N)
        for i0 in range(0, lat.N, chunk):
            sl = slice(i0, min(i0 + chunk, lat.N))
            res[sl] = -np.einsum("ik,ik->i", W[a][sl] @ Sinv, W[b][sl])
        dc[a, b] = res; dc[b, a] = res
    del W
    c = {k: c0[k] + dc[k] for k in dc}
    pref = 0.5 * ol.kappa * lat.A_cell / ol.kBT
    q0 = pref * mean_quadratic(m, {k: c0[k] for k in dc}, ol.s4) - rho * (m["gx"] ** 2 + m["gy"] ** 2)
    q1 = pref * mean_quadratic(m, c, ol.s4) - pref * mean_quadratic(m, {k: c0[k] for k in dc}, ol.s4)
    dist = np.linalg.norm(lat.min_image(np.zeros(2)), axis=1)
    edges = np.arange(0, (rho_out or L / 2) + width + 3, 1.0)
    prof = np.histogram(dist, edges, weights=q0 + q1)[0]
    return dict(gamma=float((q0 + q1).sum()), gamma_bulk=float(q0.sum()), gamma_edge=float(q1.sum()),
                K_G=float(vals @ v) / ol.kBT, n_constr=int(m_tot), radial_edges=edges.tolist(),
                radial_density=prof.tolist())


def rho_selfenergy(ol):
    """Tensão induzida pela autoenergia: coeficiente de Σ|∇h|² em H_ef,2 = pref Σ ∂f/∂c(c0)·uu."""
    c0 = ol.uniform_cov()
    g = _wick_grad({k: c0[k] for k in OneLoop.PAIRS + tuple((b, a) for a, b in OneLoop.PAIRS)}, ol.s4)
    return 0.5 * ol.kappa * ol.lat.A_cell / ol.kBT * g["gx", "gx"]


def tilt_decomposition(ol, radius, rho, chunk=16384):
    """Decompõe γ_disco (inclinação imposta n = x̂) usando C_fixa = C_livre − Σ_α ψ_α ψ_αᵀ Var(n_α):
       P1 = autoenergia − tensão  (c₀: δκ_ef ∫(∇²ψ)², não local, ~ ln(ξ)/Λ)
       P2 = parte de borda com o disco de inclinação livre (δc_livre, localizada)
       P3 = modo mole: −Var(n) Σ_α mq(ψ_x, Dψ_α Dψ_α)  (~ −6 H₄(ψ)/K_G + mistos, O(1) + O(1/Λ))
       ψ_α = campo médio por unidade de inclinação α. Retorna também γ = P1+P2+P3 (deve igualar single_disc_tilt)."""
    lat = ol.lat
    pref = 0.5 * ol.kappa * lat.A_cell / ol.kBT
    c0 = ol.uniform_cov(); c0f = {k: c0[k] for k in [p for p in OneLoop.PAIRS] + [(b, a) for a, b in OneLoop.PAIRS]}
    # médias ψ_x, ψ_y com inclinação fixa
    ol.prepare(radius, bc="tilt_fixed")
    cf = sla.cho_factor(ol.S11)
    psi = {}
    for ax, col in (("x", 2), ("y", 3)):
        v = sla.cho_solve(cf, ol.Q.T @ ol.d[:, col])
        psi[ax] = {a: ol.W1[a] @ v for a in FUNCS}
        if ax == "x":
            KG = float((ol.Q.T @ ol.d[:, 2]) @ v) / ol.kBT
    # covariância com inclinação livre (só deformações fixas)
    ol.prepare(radius, bc="free")
    Sinv = sla.cho_solve(sla.cho_factor(ol.S11), np.eye(ol.S11.shape[0]))
    dcf = {}
    for a, b in OneLoop.PAIRS:
        res = np.empty(lat.N)
        for i0 in range(0, lat.N, chunk):
            sl = slice(i0, min(i0 + chunk, lat.N))
            res[sl] = -np.einsum("ik,ik->i", ol.W1[a][sl] @ Sinv, ol.W1[b][sl])
        dcf[a, b] = res; dcf[b, a] = res
    m = psi["x"]
    P1 = pref * mean_quadratic(m, c0f, ol.s4).sum() - rho * (m["gx"] ** 2 + m["gy"] ** 2).sum()
    P2 = pref * mean_quadratic(m, dcf, ol.s4).sum()
    soft = {}
    for a in FUNCS:
        for b in FUNCS:
            soft[a, b] = -(psi["x"][a] * psi["x"][b] + psi["y"][a] * psi["y"][b]) / KG
    P3 = pref * mean_quadratic(m, soft, ol.s4).sum()
    # H₄ clássico do campo ψ_x (para a estimativa −6H₄/K_G)
    f4 = (0.5 * m["a"] ** 2 * (m["gx"] ** 2 + m["gy"] ** 2) + (m["tx"] * m["gx"] + m["ty"] * m["gy"]) *
          (m["gx"] ** 2 + m["gy"] ** 2) - ol.s4 * (m["gx"] ** 2 + m["gy"] ** 2) ** 2)
    return dict(P1=float(P1), P2=float(P2), P3=float(P3), gamma=float(P1 + P2 + P3), K_G=KG,
                H4psi=float(pref * f4.sum()), grad2psi=float((m["gx"] ** 2 + m["gy"] ** 2).sum() * lat.A_cell),
                lap2psi=float((m["a"] ** 2).sum() * lat.A_cell))


def _pc(A, B, s4=0.0):
    """Σ_monômios coef Σ_6 pares A_{u_p u_q} B_{u_r u_s} (por sítio). W(C) = ½ _pc(C, C)."""
    out = 0.0
    mons = MONOMIALS + ((-s4, ("gx", "gx", "gx", "gx")), (-2 * s4, ("gx", "gx", "gy", "gy")),
                        (-s4, ("gy", "gy", "gy", "gy"))) if s4 else MONOMIALS
    for coef, u in mons:
        for p, q, r, s in _PAIRINGS:
            out = out + coef * A[u[p], u[q]] * B[u[r], u[s]]
    return out


def pair_soft_split(ol, radius, s, rho, direction="e1", chunk=16384):
    """Par com inclinações livres: C_livre = C_fixa + S, S = Σ_kl ψ_k (K⁻¹)_kl ψ_lᵀ (4 modos de inclinação).
    ⟨H₄⟩ − uniforme = ½pc(C_f,C_f) + pc(S,C_f) + ½pc(S,S) − (uniforme); cada parte com −ρ Σ (componente gg).
    Retorna os três termos (k_BT), tr K⁻¹ (= Σ⟨|n|²⟩) e a matriz K (rigidez gaussiana das inclinações)."""
    lat, L = ol.lat, ol.lat.L
    ol.prepare(radius, bc="tilt_fixed")
    Q, d, m1 = ol.Q, ol.d, ol.m1
    si, sj = (s, 0) if direction == "e1" else (s, s)
    di, dj = ol._didj
    S12 = Q.T @ ol.g[(di + si).astype(int) % L, (dj + sj).astype(int) % L] @ Q
    Smat = np.block([[ol.S11, S12], [S12.T, ol.S11]])
    Sinv = sla.cho_solve(sla.cho_factor(Smat), np.eye(2 * m1))
    z = np.zeros(m1); qx, qy = Q.T @ d[:, 2], Q.T @ d[:, 3]
    V = np.column_stack([np.r_[qx, z], np.r_[qy, z], np.r_[z, qx], np.r_[z, qy]])
    Z = Sinv @ V; K = V.T @ Z; Kinv = np.linalg.inv(K)
    p, q = lat.ij[:, 0], lat.ij[:, 1]
    src2 = ((p - si) % L) * L + (q - sj) % L
    c0 = ol.uniform_cov()
    keys = [(a, b) for a in FUNCS for b in FUNCS]
    tot = dict(fixA=0.0, SC0=0.0, SCf=0.0, SS=0.0, gg_fix=0.0, gg_soft=0.0)
    pref = 0.5 * ol.kappa * lat.A_cell / ol.kBT
    for i0 in range(0, lat.N, chunk):
        sl = slice(i0, min(i0 + chunk, lat.N))
        W = {a: np.hstack([ol.W1[a][sl], ol.W1[a][src2[sl]]]) for a in FUNCS}
        U = {a: W[a] @ Sinv for a in FUNCS}
        Psi = {a: W[a] @ Z for a in FUNCS}                      # n_sítios × 4
        PK = {a: Psi[a] @ Kinv for a in FUNCS}
        Cf = {(a, b): c0[a, b] - np.einsum("ik,ik->i", U[a], W[b]) for a, b in keys}
        Sf = {(a, b): np.einsum("ik,ik->i", PK[a], Psi[b]) for a, b in keys}
        C0 = {k: np.full(sl.stop - sl.start, c0[k]) for k in keys}
        tot["fixA"] += pref * (0.5 * _pc(Cf, Cf, ol.s4) - 0.5 * _pc(C0, C0, ol.s4)).sum()
        tot["SC0"] += pref * _pc(Sf, C0, ol.s4).sum()
        tot["SCf"] += pref * _pc(Sf, Cf, ol.s4).sum()
        tot["SS"] += pref * _pc(Sf, Sf, ol.s4).sum()
        tot["gg_fix"] += (Cf["gx", "gx"] + Cf["gy", "gy"] - c0["gx", "gx"] - c0["gy", "gy"]).sum()
        tot["gg_soft"] += (Sf["gx", "gx"] + Sf["gy", "gy"]).sum()
    # análogos do disco isolado: B1 ↔ P1 (autoenergia), B2 ↔ P2 (borda, δC_livre), −pc(S,S) ↔ P3, +½pc(S,S) quártico
    out = dict(A=tot["fixA"] - rho * tot["gg_fix"], B1=tot["SC0"] - rho * tot["gg_soft"],
               B2=tot["SCf"] - tot["SC0"] + tot["SS"], SS=tot["SS"], trKinv=float(np.trace(Kinv)), K=K.tolist())
    out["P3like"] = -out["SS"]; out["quartic"] = 0.5 * out["SS"]
    out["total"] = out["A"] + out["B1"] + out["B2"] - 0.5 * out["SS"]
    return out
