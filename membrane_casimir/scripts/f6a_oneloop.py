"""F6a — correção não linear de Helfrich a um laço (O(ε), ε = k_BT/κ), exata via Wick.

Saídas: results/f6a_summary.json, results/f6a_oneloop.png
1) Checagem: Σ⟨|∇h|²⟩/N cresce como (1/2π) ln L  =>  δκ/κ = −(3/2)⟨|∇h|²⟩ = −(3 k_BT/4πκ) ln L (Peliti–Leibler).
2) Para r = 2, 3, 4 (L = 512): D(R) = V₁(R) − V₁(2R) para
     H4  : ⟨H_4⟩_R
     gg  : Σ_i ⟨|∇h_i|²⟩_R  (termo de medida/tensão; entra com −α/2 ou σA_c/2)
     ren : H4 − ρ·gg, com ρ = (A_c/2)(½⟨a²⟩ + 2⟨t·g⟩) = tensão induzida obtida da autoenergia da membrana livre.
   Amplitude da cauda: V₁ ≈ −A/R²  =>  A = −R² D(R)/(1 − 1/4).
"""
import json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop

out = {"kappa_renormalization": {}}
for L in (64, 128, 256, 512):
    c0 = OneLoop(TriangularLattice(L)).uniform_cov()
    out["kappa_renormalization"][L] = c0["gx", "gx"] + c0["gy", "gy"]
Ls = np.array(list(out["kappa_renormalization"])); gg = np.array(list(out["kappa_renormalization"].values()))
out["d<|grad h|^2>/dlnL"] = float(np.polyfit(np.log(Ls), gg, 1)[0])
out["expected_1/(2pi)"] = 1 / (2 * np.pi)

L = 512
lat = TriangularLattice(L); ol = OneLoop(lat); c0 = ol.uniform_cov()
rho = 0.5 * lat.A_cell * (0.5 * c0["a", "a"] + 2 * (c0["tx", "gx"] + c0["ty", "gy"]))
out["rho_induced_tension"] = rho
Rs = np.array([11, 16, 22, 32, 45, 64])
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
out["tails"] = {}
t0 = time.time()
for r, mk in ((2.0, "o"), (3.0, "s"), (4.0, "^")):
    n = ol.prepare(r); a = np.sqrt(n * lat.A_cell / np.pi) - 0.75
    vals = {x: ol.free_energy_correction(int(x)) for x in sorted(set(Rs.tolist() + (2 * Rs).tolist()))}
    DH = np.array([vals[x][0] - vals[2 * x][0] for x in Rs])
    DG = np.array([vals[x][1] - vals[2 * x][1] for x in Rs])
    Dr = DH - rho * DG
    res = dict(a_ef=a, R=Rs.tolist(), D_H4=DH.tolist(), D_gg=DG.tolist(), D_ren=Dr.tolist(),
               A_ren=(-Dr * Rs**2 / 0.75).tolist(), A_ren_over_a4=(-Dr * Rs**2 / 0.75 / a**4).tolist(),
               tail_ratio_H4_over_gg=(DH / DG).tolist(),
               local_exponent_ren=(-np.diff(np.log(np.abs(Dr))) / np.diff(np.log(Rs))).tolist())
    out["tails"][r] = res
    ax[0].plot(Rs, -DH * Rs**2 / a**4, mk + "-", label=f"r={r:g}")
    ax[1].plot(Rs, DG * Rs**2 / a**4, mk + "-", label=f"r={r:g}")
    ax[2].plot(Rs, -Dr * Rs**2 / a**4, mk + "-", label=f"r={r:g}")
    print(f"r={r} [{time.time()-t0:.0f}s]", flush=True)
for k, t in enumerate([r"$-R^2 D_{H_4}/a_{ef}^4$", r"$R^2 D_{gg}/a_{ef}^4$", r"$-R^2 D_{ren}/a_{ef}^4$"]):
    ax[k].set_xscale("log"); ax[k].set_xlabel(r"$R/a_0$"); ax[k].set_ylabel(t); ax[k].legend(fontsize=7)
ax[0].set_title(r"$\langle H_4\rangle_R$"); ax[1].set_title(r"$\sum_i\langle|\nabla h_i|^2\rangle_R$")
ax[2].set_title("após contratermo de tensão (autoenergia)")
fig.suptitle(r"Cauda $\propto R^{-2}$ da correção a um laço; $D(R)=V_1(R)-V_1(2R)$, L=512", fontsize=10)
fig.tight_layout(); fig.savefig("results/f6a_oneloop.png", dpi=150)
json.dump(out, open("results/f6a_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "tails"}, indent=1, default=float))
