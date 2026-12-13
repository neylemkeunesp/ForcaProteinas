"""F9 — resumo: γ_disco(ξ) contra γ_par(ξ) (valor que zera a cauda R⁻² no par) e c₁ com a cauda removida.
Saídas: results/f9_summary.json, results/f9_tension.png"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = json.load(open("results/f9_tension.json")); G = json.load(open("results/f9_gamma_xi.json"))
f6 = json.load(open("results/f6d_scheme.json"))["radii"]
summ = {}
for k, v in P.items():
    y = np.array(v["D_total"]) - v["rho"] * np.array(v["D_gg"]); R = np.array(v["R"]); m = R >= 16
    X = np.column_stack([np.array(v["D_tilt"])[m], np.array(v["D_G"])[m]])
    s, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    summ[k] = dict(r=v["r"], xi=v["xi"], a_ef=v["a_ef"], gamma_disc=v["gamma"], gamma_pair=float(s[0]), c1=float(6 * s[1]))
c1 = np.array([d["c1"] for d in summ.values()])
out = dict(cases=summ, c1_mean=float(c1.mean()), c1_std=float(c1.std(ddof=1)))
json.dump(out, open("results/f9_summary.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, r in enumerate(("3", "4", "6", "8")):
    xs, gs = [], []
    for key, d in G.items():
        L, xi = key.split("/")
        if r in d and not (xi == "64" and L == "512"):
            xs.append(float(xi)); gs.append(d[r]["gamma"])
    o = np.argsort(xs); gp = f6[f"{float(r)}"]["gamma_r"]
    ax[0].plot(np.array(xs)[o], np.array(gs)[o] / gp, "o-", color=f"C{k}", label=f"r={r} isolated disc")
    pts = [(d["xi"], d["gamma_pair"]) for d in summ.values() if f"{d['r']:g}" == r]
    ax[0].plot([p[0] for p in pts], [p[1] / gp for p in pts], "s", mfc="none", ms=9, color=f"C{k}")
ax[0].axhline(1, color="k", lw=0.6); ax[0].set_xscale("log"); ax[0].set_xlabel(r"$\xi/a_0$")
ax[0].set_ylabel(r"$\gamma/\gamma_r^{pair}(\sigma=0)$"); ax[0].legend(fontsize=7)
ax[0].set_title("γ: isolated disc (●) and value cancelling the pair tail (□)")
ax[1].plot([d["a_ef"] for d in summ.values()], c1, "o")
for d in summ.values():
    ax[1].annotate(f"ξ={d['xi']:g}", (d["a_ef"], d["c1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel(r"$a_{ef}/a_0$"); ax[1].set_ylabel(r"$c_1$")
ax[1].set_title(f"c₁ with tail removed: {c1.mean():.2f} ± {c1.std(ddof=1):.2f} (spread)")
fig.tight_layout(); fig.savefig("results/f9_tension.png", dpi=150)
print(json.dumps(out, indent=1))
