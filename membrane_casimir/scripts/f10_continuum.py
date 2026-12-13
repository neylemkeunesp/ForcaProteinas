"""F10 — teoria contínua do módulo de inclinação induzido.

(1) Campo médio do disco inclinado com tensão: f(r) = A/r + B K₁(r/ξ); K_G exato contínuo e assintótico 4πκ/Λ,
    Λ = ln(2ξ/a) − γ_E. (2) Decomposição exata γ_disco = P1 + P2 + P3 (casimir.oneloop.tilt_decomposition) e
    extrapolação linear em 1/Λ. Saídas: results/f10_continuum.json, results/f10_continuum.png
"""
import json
import numpy as np
from scipy.special import k1, kn
from scipy.integrate import quad
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, tilt_decomposition, rho_selfenergy


def KG_continuum(a, xi):
    s = 1 / xi**2; k1p = lambda x: -(kn(0, x) + kn(2, x)) / 2
    A, B = np.linalg.solve([[1 / a, k1(a / xi)], [-1 / a**2, k1p(a / xi) / xi]], [a, 1])
    f = lambda r: A / r + B * k1(r / xi); fp = lambda r: -A / r**2 + B * k1p(r / xi) / xi
    bend = quad(lambda r: (B * k1(r / xi) / xi**2) ** 2 * np.pi * r, a, 60 * xi, limit=400)[0]
    ten = quad(lambda r: (fp(r) ** 2 + f(r) ** 2 / r**2) * np.pi * r, a, 60 * xi, limit=400)[0]
    return bend + s * ten + s * np.pi * a**2


cases = [(512, 16), (512, 32), (1024, 64), (1024, 128)]
pair = json.load(open("results/f9_summary.json"))["cases"]
out = {}
import sys
PLOT_ONLY = sys.argv[1:] == ["--plot"]   # só refaz a figura a partir do json
RADII = [] if PLOT_ONLY else ([float(x) for x in sys.argv[1:]] or [4.0, 6.0])
for r in RADII:
    rows = []
    for L, xi in cases:
        ol = OneLoop(TriangularLattice(L), sigma=xi**-2.0); rho = rho_selfenergy(ol)
        d = tilt_decomposition(ol, r, rho)
        n = len(ol.d); a = float(np.sqrt(n * ol.lat.A_cell / np.pi) - 0.75)
        Lam = float(np.log(2 * xi / a) - np.euler_gamma)
        d.update(xi=xi, L=L, a_ef=a, Lambda=Lam, KG_cont=KG_continuum(a, xi), KG_asym=4 * np.pi / Lam)
        rows.append(d); print(r, xi, {k: round(v, 4) for k, v in d.items()}, flush=True)
    x = np.array([1 / d["Lambda"] for d in rows])
    ext = {}
    for P in ("P1", "P2", "P3", "gamma"):
        y = np.array([d[P] for d in rows]); c = np.polyfit(x[1:], y[1:], 1)      # ξ ≥ 32
        ext[P] = dict(inf=float(c[1]), slope=float(c[0]))
    gp = [v["gamma_pair"] for v in pair.values() if v["r"] == r]
    out[str(r)] = dict(rows=rows, extrap=ext, gamma_pair=gp)
try:
    prev = json.load(open("results/f10_continuum.json")); prev.update(out); out = prev
except FileNotFoundError:
    pass
json.dump(out, open("results/f10_continuum.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, (r, o) in enumerate(out.items()):
    rows = o["rows"]; xi = [d["xi"] for d in rows]
    ax[0].plot(xi, [d["K_G"] for d in rows], "o", color=f"C{k}", label=f"lattice r={float(r):g}")
    ax[0].plot(xi, [d["KG_cont"] for d in rows], "-", color=f"C{k}", label="exact continuum")
    ax[0].plot(xi, [d["KG_asym"] for d in rows], ":", color=f"C{k}", label=r"$4\pi\kappa/\Lambda$")
    x = np.array([1 / d["Lambda"] for d in rows])
    for P, mk in (("P1", "v"), ("P2", "^"), ("P3", "s"), ("gamma", "o")):
        y = [d[P] for d in rows]; e = o["extrap"][P]
        ax[1].plot(x, y, mk + "-", color=f"C{k}", ms=4, label=f"{P} r={float(r):g}" if k == 0 else None)
        ax[1].plot([0, x[1]], [e["inf"], e["inf"] + e["slope"] * x[1]], ":", color=f"C{k}", lw=0.8)
    for g in o["gamma_pair"]:
        ax[1].plot(0, g, "*", ms=10, color=f"C{k}")
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$\xi/a_0$"); ax[0].set_ylabel(r"$K_G$"); ax[0].legend(fontsize=6)
ax[0].set_title("Gaussian tilt stiffness")
ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xlabel(r"$1/\Lambda$"); ax[1].legend(fontsize=6, ncol=2)
ax[1].set_title("decomposition of γ_disc (★: pair γ)")
fig.tight_layout(); fig.savefig("results/f10_continuum.png", dpi=150)
for r, o in out.items():
    print(r, {P: round(e["inf"], 3) for P, e in o["extrap"].items()}, "γ_par", np.round(o["gamma_pair"], 3))
