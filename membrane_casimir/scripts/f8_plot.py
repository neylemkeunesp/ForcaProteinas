"""F8 — γ(ρ_out) na coroa engastada contra γ periódico (L) e γ ajustado no par. Saída: results/f8_annulus.png"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("results/f8_annulus.json"))["radii"]
fit = json.load(open("results/f6d_scheme.json"))["radii"]
pbc = {L: json.load(open(f"results/f7_tilt_L{L}.json"))["radii"] for L in (128, 256, 512)}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, (r, d) in enumerate(sorted(D.items(), key=lambda x: float(x[0]))):
    ro = np.array(sorted(float(x) for x in d)); g = np.array([d[str(x)]["gamma"] for x in ro])
    K = np.array([d[str(x)]["K_G"] for x in ro]); gp = fit[r]["gamma_r"]
    ax[0].plot(ro, g / gp, "o-", ms=3, color=f"C{k}", label=f"r={float(r):g}")
    ax[0].plot([L / 2 for L in pbc], [pbc[L][r]["gamma"] / gp for L in pbc], "s--", ms=4, mfc="none", color=f"C{k}")
    ax[1].plot(K, g, "o-", ms=3, color=f"C{k}", label=f"r={float(r):g}")
    ax[1].axhline(gp, color=f"C{k}", lw=0.6, ls=":")
ax[0].axhline(1, color="k", lw=0.6); ax[0].set_xscale("log")
ax[0].set_xlabel(r"$\rho_{out}/a_0$ (coroa, —)   ou   $L/2$ (periódico, - -)"); ax[0].set_ylabel(r"$\gamma/\gamma_r^{par}$")
ax[0].legend(fontsize=7); ax[0].set_title("γ corre com a escala IR")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$K_G$ (rigidez gaussiana da inclinação)"); ax[1].set_ylabel(r"$\gamma$")
ax[1].set_title("γ contra $K_G$ (pontilhado: ajuste no par)")
fig.tight_layout(); fig.savefig("results/f8_annulus.png", dpi=150)
