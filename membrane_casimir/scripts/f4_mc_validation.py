"""F4 — validação do Monte Carlo (HMC + TI/BAR) contra o motor exato.

Sistema: L = 24, discos rígidos de raio r = 2 (bc = free) impostos por penalidade harmônica
    H_lam(h) = ½ hᵀ M h + (K/2) hᵀ [C_1 + (1-lam) C_a + lam C_b] h,
com o disco 2 movido de R_a = 6 a R_b = 12 (= L/2) ao longo de e1.
  ΔF_K = ∫₀¹ dλ ⟨(K/2) hᵀ (C_b − C_a) h⟩_λ          (TI, Gauss–Legendre)
       = soma de BARs entre janelas uniformes            (BAR)
Referência exata no mesmo K: ½ [ln det' A_1 − ln det' A_0] (denso). K → ∞ recupera o vínculo rígido
(motor de Green). Também mede τ do modo mais lento: HMC × Metropolis local (F1).
"""
import json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from casimir.lattice import TriangularLattice
from casimir.operators import stiffness
from casimir.constraints import rigidity_penalty
from casimir.solvers.hmc import HMC, FourierMass, DenseMass
from casimir.solvers.green import GreenSolver

L, r, K = 24, 2.0, 10.0
sa, sb = 6, 12
lat = TriangularLattice(L)
M = stiffness(lat)
C1 = rigidity_penalty(lat, np.zeros(2), r)
Ca = rigidity_penalty(lat, sa * lat.e1, r)
Cb = rigidity_penalty(lat, sb * lat.e1, r)
D = (Cb - Ca).tocsr()
J = np.ones((lat.N, lat.N)) / lat.N
out = {"L": L, "r": r, "K": K, "R_a": sa, "R_b": sb}


def A(lam, K=K):
    return (M + K * (C1 + (1 - lam) * Ca + lam * Cb)).tocsr()


def exact_dF(K):
    ld = [np.linalg.slogdet(A(l, K).toarray() + J)[1] for l in (0.0, 1.0)]
    return 0.5 * (ld[1] - ld[0])


def exact_integrand(lam):
    Ainv = np.linalg.inv(A(lam).toarray() + J)
    return 0.5 * K * np.sum(Ainv * D.toarray())


# exato: convergência em K e limite rígido
gs = GreenSolver(lat)
_, Fh, _, _ = gs.free_energy_pair(r, [sa, sb])
out["exact_hard"] = float(Fh[1] - Fh[0])
out["exact_vs_K"] = {k: float(exact_dF(k)) for k in (1.0, 10.0, 100.0, 1000.0, 1e4)}
out["exact_K"] = out["exact_vs_K"][K]


def run_window(lam, n, mass="fourier", seed=0, burn=300):
    Al = A(lam)
    mass_obj = FourierMass(lat, m0=0.0) if mass == "fourier" else DenseMass(Al.toarray() + J)
    hmc = HMC(lambda h: 0.5 * h @ (Al @ h), lambda h: Al @ h, mass_obj, eps=0.15, n_leap=10, seed=seed)
    h = np.zeros(lat.N)
    for _ in range(burn):
        h = hmc.step(h)
    u = np.empty(n)
    for t in range(n):
        h = hmc.step(h)
        u[t] = 0.5 * K * h @ (D @ h)
    return u, hmc.acceptance


def tau_int(x):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(np.concatenate([x, np.zeros_like(x)]))
    ac = np.fft.irfft(np.abs(f) ** 2)[:n] / np.arange(n, 0, -1); ac /= ac[0]
    t = 0.5
    for k in range(1, n // 4):
        t += ac[k]
        if k >= 6 * t:
            break
    return t


t0 = time.time()
# --- TI com Gauss-Legendre ---
nodes, weights = np.polynomial.legendre.leggauss(8)
lams, wts = 0.5 * (nodes + 1), 0.5 * weights
N_SAMP = 60000
ti_mean, ti_err, ti_exact, accs = [], [], [], []
for i, l in enumerate(lams):
    u, acc = run_window(l, N_SAMP, seed=i)
    tau = tau_int(u)
    ti_mean.append(u.mean()); ti_err.append(u.std() * np.sqrt(2 * tau / len(u)))
    ti_exact.append(exact_integrand(l)); accs.append(acc)
ti_mean, ti_err = np.array(ti_mean), np.array(ti_err)
out["TI"] = dict(dF=float(wts @ ti_mean), err=float(np.sqrt(np.sum((wts * ti_err) ** 2))),
                 dF_exact_quadrature=float(wts @ np.array(ti_exact)),
                 acceptance=float(np.mean(accs)),
                 integrand_z_scores=((ti_mean - ti_exact) / ti_err).round(2).tolist())
print("TI", out["TI"], f"[{time.time()-t0:.0f}s]", flush=True)

# --- BAR entre janelas uniformes ---
grid = np.linspace(0, 1, 11)
samples = [run_window(l, 24000, seed=100 + i)[0] for i, l in enumerate(grid)]


def bar(w_f, w_r):
    """w_f = β(U_j − U_i) amostrado em i; w_r = β(U_i − U_j) amostrado em j. Retorna ΔF_ij."""
    nf, nr = len(w_f), len(w_r); Mr = np.log(nf / nr)
    g = lambda dF: np.sum(1 / (1 + np.exp(Mr + w_f - dF))) - np.sum(1 / (1 + np.exp(-Mr + w_r + dF)))
    return brentq(g, -50, 50)


dF_bar, var_bar = 0.0, 0.0
for i in range(len(grid) - 1):
    dl = grid[i + 1] - grid[i]
    wf, wr = dl * samples[i], -dl * samples[i + 1]
    d = bar(wf, wr)
    # erro por bootstrap em blocos
    bs = []
    rng = np.random.default_rng(i)
    nb = 40; bl = len(wf) // nb
    for _ in range(100):
        idx = rng.integers(0, nb, nb)
        bs.append(bar(np.concatenate([wf[k*bl:(k+1)*bl] for k in idx]),
                      np.concatenate([wr[k*bl:(k+1)*bl] for k in rng.integers(0, nb, nb)])))
    dF_bar += d; var_bar += np.var(bs)
out["BAR"] = dict(dF=float(dF_bar), err=float(np.sqrt(var_bar)))
print("BAR", out["BAR"], f"[{time.time()-t0:.0f}s]", flush=True)

# --- eficiência: modo mais lento, HMC (massa de Fourier) × Metropolis local (F1: τ ≈ 4900 sweeps em L=24) ---
Mf = stiffness(lat)
hmc = HMC(lambda h: 0.5 * h @ (Mf @ h), lambda h: Mf @ h, FourierMass(lat), seed=7)
h = np.zeros(lat.N); x = []
phase = np.exp(-2j * np.pi * np.arange(L) / L)
for t in range(20000):
    h = hmc.step(h)
    x.append((h.reshape(L, L).sum(1) * phase).sum().real)
tau_h = tau_int(np.array(x))
out["tau_slowest_mode"] = dict(hmc_steps=tau_h, hmc_gradient_evals=tau_h * 10,
                               local_metropolis_sweeps_F1=4923.0)

# --- figura ---
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
ll = np.linspace(0.005, 0.995, 60)
ax[0].plot(ll, [exact_integrand(l) for l in ll], "k-", lw=1, label="exato")
ax[0].errorbar(lams, ti_mean, ti_err, fmt="o", ms=4, label="HMC")
ax[0].set_xlabel(r"$\lambda$"); ax[0].set_ylabel(r"$\langle \frac{K}{2} h^T(C_b-C_a)h\rangle_\lambda$")
ax[0].legend(); ax[0].set_title(f"TI, L={L}, r={r:g}, K={K:g}")
ks = np.array(list(out["exact_vs_K"])); vs = np.array(list(out["exact_vs_K"].values()))
ax[1].semilogx(ks, vs, "o-", label=r"exato, $\Delta F_K$")
ax[1].axhline(out["exact_hard"], color="k", ls="--", lw=0.8, label="vínculo rígido (Green)")
ax[1].errorbar([K], [out["TI"]["dF"]], [out["TI"]["err"]], fmt="s", color="C3", label="HMC TI")
ax[1].errorbar([K * 1.15], [out["BAR"]["dF"]], [out["BAR"]["err"]], fmt="^", color="C2", label="HMC BAR")
ax[1].set_xlabel("K"); ax[1].set_ylabel(r"$F(R_b)-F(R_a)$ [$k_BT$]"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/f4_mc_validation.png", dpi=150)
json.dump(out, open("results/f4_summary.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=1, default=float))
