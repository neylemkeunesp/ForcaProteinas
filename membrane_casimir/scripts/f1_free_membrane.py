"""F1 — membrana livre: dispersão, equipartição e espectro por MC local.

Saídas: results/f1_*.png e results/f1_summary.json
"""
import json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from casimir.lattice import TriangularLattice
from casimir.operators import laplacian_eigenvalues, wavevectors
from casimir.solvers.mc import LocalMetropolis

out = {}

# 1) dispersão
lat = TriangularLattice(96)
lam, k = laplacian_eigenvalues(96).ravel(), wavevectors(lat).ravel()
m = k > 0
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].loglog(k[m], -lam[m], ".", ms=2, label=r"$-\lambda(\mathbf{k})$ rede")
ax[0].loglog(k[m], k[m] ** 2, "k-", lw=1, label=r"$k^2$")
ax[0].set_xlabel(r"$k a_0$"); ax[0].legend()
small = m & (k < 0.5)
ax[1].plot(k[small], -lam[small] / k[small] ** 2, ".", ms=3)
ax[1].set_xlabel(r"$k a_0$"); ax[1].set_ylabel(r"$-\lambda/k^2$")
fig.tight_layout(); fig.savefig("results/f1_dispersion.png", dpi=150)
out["dispersion_max_rel_dev_k<0.2"] = float(np.max(np.abs(-lam[m & (k < 0.2)] / k[m & (k < 0.2)] ** 2 - 1)))

# 2) MC local: equipartição e espectro, L = 16
L = 16
lat = TriangularLattice(L)
mc = LocalMetropolis(lat, seed=11)
mc.run(5000)
n_blocks, sweeps_per_block = 400, 4000  # > 2 tau do modo mais lento
E_all, Sk = [], np.zeros((L, L))
t0 = time.time()
for b in range(n_blocks):
    E, acc = mc.run(sweeps_per_block, sample_every=10)
    E_all.append(E)
    hk = np.fft.fft2((mc.h - mc.h.mean()).reshape(L, L), norm="ortho")
    Sk += np.abs(hk) ** 2
Sk /= n_blocks
E_all = np.concatenate(E_all)
blocks = E_all.reshape(n_blocks, -1).mean(1)
out["mc_L"] = L
out["mc_acceptance"] = float(acc)
out["mc_betaH_mean"] = float(E_all.mean())
out["mc_betaH_err"] = float(blocks.std(ddof=1) / np.sqrt(n_blocks))
out["mc_betaH_target"] = (lat.N - 1) / 2
out["mc_time_s"] = time.time() - t0

lam = laplacian_eigenvalues(L)
pred = 1.0 / (lat.A_cell * lam**2 + 1e-300)
ratio = (Sk / pred).ravel()[1:]
kk = wavevectors(lat).ravel()[1:]
out["spectrum_ratio_mean"] = float(ratio.mean())
out["spectrum_ratio_std"] = float(ratio.std())
idx = np.argsort(kk)
out["spectrum_ratio_lowest6_modes"] = ratio[idx[:6]].round(3).tolist()

fig, ax = plt.subplots(figsize=(4.8, 3.6))
ax.semilogx(kk, ratio, ".", ms=4)
ax.axhline(1, color="k", lw=1)
ax.set_xlabel(r"$k a_0$"); ax.set_ylabel(r"$\langle|h_k|^2\rangle\,\kappa A_c\lambda_k^2/k_BT$")
ax.set_title(f"MC local, L={L}, {n_blocks} amostras")
fig.tight_layout(); fig.savefig("results/f1_spectrum.png", dpi=150)

# 3) tempo de relaxação do modo mais lento vs L (motiva HMC/Fourier na F4)
taus = {}
for L in (8, 12, 16, 24):
    lat = TriangularLattice(L); mc = LocalMetropolis(lat, seed=3)
    mc.run(2000)
    n = 40 * L**4 // 16 + 20000
    x = np.empty(n)
    phase = np.exp(-2j * np.pi * np.arange(L) / L)
    for t in range(n):
        mc.run(1)
        x[t] = (mc.h.reshape(L, L).sum(1) * phase).sum().real
    x -= x.mean()
    f = np.fft.rfft(np.concatenate([x, np.zeros_like(x)]))
    ac = np.fft.irfft(np.abs(f) ** 2)[:n] / np.arange(n, 0, -1)
    ac /= ac[0]
    cut = np.argmax(ac < 0.3)
    lags = np.arange(1, cut)
    taus[L] = float(-1.0 / np.polyfit(lags, np.log(ac[1:cut]), 1)[0])   # tau exponencial
out["tau_exp_slowest_mode_sweeps"] = taus
Ls = np.array(list(taus)); ts = np.array(list(taus.values()))
out["tau_exponent_fit"] = float(np.polyfit(np.log(Ls), np.log(ts), 1)[0])

json.dump(out, open("results/f1_summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
