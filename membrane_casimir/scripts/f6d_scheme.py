"""F6d — c₁ num esquema de renormalização explícito.

Esquema: (i) tensão de bulk σ = ρ (autoenergia da membrana livre, sem ajuste);
         (ii) contratermo de borda γ_r · Σ_α ⟨|n_α|²⟩ por raio, escolhido para anular a cauda R⁻².
Para cada r:  D_total − ρ D_gg = γ_r D_tilt + c_r a_ef⁴ (R⁻⁴ − (2R)⁻⁴),  com 2 parâmetros (γ_r, c_r).
c_r é a correção O(ε) ao coeficiente: V = −k_BT [6 + c₁ ε] a⁴/R⁴ com c₁ = −c_r (convenção V₁ = −c₁ a⁴/R⁴ → D = −c₁ a⁴(...)).
Saídas: results/f6d_scheme.json, results/f6d_scheme.png
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = json.load(open("results/f6d_L512.json")); rho = src["rho"]; d = src["radii"]
ell = json.load(open("results/f6d_ell_L512.json"))
out = {"rho": rho, "radii": {}}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
rs = sorted(d, key=float)
for k, r in enumerate(rs):
    v = d[r]; a = v["a_ef"]; R = np.array(v["R"], float)
    y = np.array(v["D_total"]) - rho * np.array(v["D_gg"])
    X = np.column_stack([np.array(v["D_tilt"]), a**4 * (R**-4 - (2 * R) ** -4)])
    (gam, c), *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ np.array([gam, c])
    out["radii"][r] = dict(a_ef=a, gamma_r=gam, c1=-c, rel_resid=float(np.abs(resid).max() / np.abs(y).max()),
                           gamma_per_perimeter=gam / (2 * np.pi * a))
    Ah = lambda D: -np.array(D) * R**2 / (0.75 * a**4)
    ax[0].plot(R, Ah(np.array(v["D_lin_minus_rho_gg"])), "o-", ms=3, color=f"C{k}", label=f"r={float(r):g}")
    ax[1].plot(R, Ah(v["D_quad_edge"]), "s-", ms=3, color=f"C{k}")
    ax[1].plot(R, Ah(v["D_quad_far"]), "^:", ms=3, color=f"C{k}")
for r, rec in ell.items():
    es = [1, 2, 3, 6, 12, 24]
    ax[2].plot(es, [rec[f"quad_far_ell{e}"][-1] for e in es], "o-", label=f"r={float(r):g}")
ax[0].set_title(r"linear $-\rho\,\Sigma\langle|\nabla h|^2\rangle$ (sem ajuste)")
ax[1].set_title("quadrático: borda (■) e longe (▲), ℓ = 3")
ax[2].set_title("parte 'longe' vs largura ℓ da faixa de borda")
for i in (0, 1):
    ax[i].set_xscale("log"); ax[i].set_xlabel(r"$R/a_0$"); ax[i].set_ylabel(r"$\hat A=-R^2D/(0.75a_{ef}^4)$")
ax[0].legend(fontsize=6); ax[0].axhline(0, color="k", lw=0.5)
ax[2].set_xscale("log"); ax[2].set_xlabel(r"$\ell/a_0$"); ax[2].set_ylabel(r"$\hat A_{longe}$ (R=90)"); ax[2].legend(fontsize=7)
ax[2].axhline(0, color="k", lw=0.5)
fig.tight_layout(); fig.savefig("results/f6d_decomposition.png", dpi=150)
json.dump(out, open("results/f6d_scheme.json", "w"), indent=1, default=float)
for r, rec in out["radii"].items():
    print(r, {k: round(v, 4) for k, v in rec.items()})
