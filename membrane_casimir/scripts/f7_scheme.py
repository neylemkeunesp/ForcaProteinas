"""F7 — interação a um laço com contratermos fixados pelo disco isolado (sem ajuste).

D_ren(R) = D_total − ρ D_gg − γ D_tilt, com ρ da autoenergia (F6d) e γ do módulo de inclinação induzido
no disco isolado (f7_tilt_modulus.py, mesmo L). Compara com γ_r ajustado no par (F6d) e extrai c₁.
Saídas: results/f7_scheme.json, results/f7_scheme.png
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = json.load(open("results/f6d_L512.json")); rho = src["rho"]
gam = {L: json.load(open(f"results/f7_tilt_L{L}.json"))["radii"] for L in (128, 256, 512)}
fit = json.load(open("results/f6d_scheme.json"))["radii"]
out = {"rho": rho, "radii": {}}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
rs = sorted(src["radii"], key=float)
for k, r in enumerate(rs):
    v = src["radii"][r]; a = v["a_ef"]; R = np.array(v["R"], float)
    y = np.array(v["D_total"]) - rho * np.array(v["D_gg"]); Dt = np.array(v["D_tilt"])
    g = gam[512][r]["gamma"]
    z = y - g * Dt
    X4 = a**4 * (R**-4 - (2 * R) ** -4)
    c4 = np.linalg.lstsq(X4[:, None], z, rcond=None)[0][0]
    Ah = lambda D: -np.asarray(D) * R**2 / (0.75 * a**4)
    out["radii"][r] = dict(a_ef=a, gamma=g, gamma_fit_pair=fit[r]["gamma_r"],
                           gamma_L={L: gam[L][r]["gamma"] for L in gam},
                           Ahat_before=Ah(y).tolist(), Ahat_after=Ah(z).tolist(), R=R.tolist(),
                           c1_R4_only=-c4, tail_removed=float(1 - abs(Ah(z)[-1]) / abs(Ah(y)[-1])))
    ax[1].plot(R, Ah(y), "o:", ms=3, color=f"C{k}")
    ax[1].plot(R, Ah(z), "s-", ms=3, color=f"C{k}", label=f"r={float(r):g}")
rv = np.array([float(r) for r in rs])
ax[0].plot(rv, [out["radii"][r]["gamma_fit_pair"] for r in rs], "ko", mfc="none", ms=8, label="ajuste no par (F6d)")
for L, mk in ((128, "v"), (256, "^"), (512, "s")):
    ax[0].plot(rv, [gam[L][r]["gamma"] for r in rs], mk + "-", ms=4, label=f"disco isolado, L={L}")
ax[0].set_xlabel(r"$r/a_0$"); ax[0].set_ylabel(r"$\gamma$ ($k_BT$)"); ax[0].legend(fontsize=7)
ax[0].set_title("módulo de inclinação induzido")
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xscale("log"); ax[1].set_xlabel(r"$R/a_0$")
ax[1].set_ylabel(r"$\hat A=-R^2D/(0.75a_{ef}^4)$"); ax[1].legend(fontsize=6, ncol=2)
ax[1].set_title("cauda $R^{-2}$: antes (:) e depois (—) de γ")
ax[2].plot([out["radii"][r]["a_ef"] for r in rs], [out["radii"][r]["c1_R4_only"] for r in rs], "o-")
ax[2].axhline(0, color="k", lw=0.5); ax[2].set_xlabel(r"$a_{ef}/a_0$"); ax[2].set_ylabel(r"$c_1$")
ax[2].set_title(r"$c_1$ com $\rho,\gamma$ fixados (sem ajuste)")
fig.tight_layout(); fig.savefig("results/f7_scheme.png", dpi=150)
json.dump(out, open("results/f7_scheme.json", "w"), indent=1, default=float)
for r in rs:
    o = out["radii"][r]
    print(r, f"γ={o['gamma']:.3f} (par {o['gamma_fit_pair']:.3f})  Â_antes={o['Ahat_before'][-1]:.4f} "
             f"Â_depois={o['Ahat_after'][-1]:.4f}  removido={o['tail_removed']:.0%}  c1={o['c1_R4_only']:.2f}")
