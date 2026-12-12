"""F2 — raio efetivo e extração de C com o motor de Green (bc = free).

1. Para cada raio r e direção, F(R) para R em [2r+1, 40r] numa rede L = 2048.
2. Ajuste F = -k4 S4(R) + c em janelas R >= Rmin; extrapolação k4(Rmin) em (r/Rmin)^2 -> 0.
3. a_area = sqrt(n_sitios A_c / pi). Hipótese k4 = C (a_area - delta)^4:
   k4^{1/4} vs a_area é uma reta de inclinação C^{1/4}.
"""
import json, sys, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from casimir.lattice import TriangularLattice
from casimir.solvers.green import GreenSolver
from casimir.analysis.images import image_sum

L = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
radii = [2, 3, 4, 5, 6, 8, 10, 12, 14, 16]
dirs = ["e1", "e1+e2"]
lat = TriangularLattice(L)
gs = GreenSolver(lat)
out = {"L": L, "fits": {}}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
t0 = time.time()
for d, mk in zip(dirs, "os"):
    step = np.linalg.norm(lat.lattice_vector(d, 1))
    aa, k4s, k4e = [], [], []
    for r in radii:
        s = np.arange(int(np.floor(2 * r / step)) + 1, int(40 * r / step) + 1)
        R, F, Rv, n = gs.free_energy_pair(float(r), s, d)
        S4 = image_sum(Rv, lat, 4)
        x, y = [], []
        for f in np.linspace(4, 20, 33):
            m = R >= f * r
            A = np.column_stack([S4[m], np.ones(m.sum())])
            (a, c), *_ = np.linalg.lstsq(A, F[m], rcond=None)
            x.append(1 / f**2); y.append(-a)
        x, y = np.array(x), np.array(y)
        p1, p2 = np.polyfit(x, y, 1), np.polyfit(x, y, 2)
        k4, err = p2[2], abs(p2[2] - p1[1])
        a_area = np.sqrt(n * lat.A_cell / np.pi)
        aa.append(a_area); k4s.append(k4); k4e.append(err)
        out["fits"][f"{d}|{r}"] = dict(n_sites=n, a_area=a_area, k4=k4, k4_err=err,
                                       C_naive_r=k4 / r**4, C_naive_area=k4 / a_area**4)
        if d == "e1":
            ax[0].plot(x, y / a_area**4, ".-", ms=3, lw=0.5, label=f"r={r}")
        print(f"{d:6s} r={r:3d} n={n:4d} a_area={a_area:6.3f} k4={k4:11.3f}±{err:.3f} "
              f"C_area={k4/a_area**4:.4f} [{time.time()-t0:.0f}s]", flush=True)
    aa, k4s, k4e = map(np.array, (aa, k4s, k4e))
    sel = aa >= 4
    y = k4s ** 0.25
    p, cov = np.polyfit(aa[sel], y[sel], 1, cov=True)
    C, delta = p[0] ** 4, -p[1] / p[0]
    out[d] = dict(C=C, C_err=4 * p[0] ** 3 * np.sqrt(cov[0, 0]), delta=delta,
                  delta_err=float(np.sqrt(cov[1, 1]) / p[0]))
    # forma alternativa: C_area(a) = C (1 - delta/a)^4 ~ C - 4 C delta / a
    q = np.polyfit(1 / aa[sel], k4s[sel] / aa[sel] ** 4, 2)
    out[d]["C_from_1/a_extrap"] = q[2]
    ax[1].plot(aa, y, mk, label=d)
    ax[1].plot(aa, np.polyval(p, aa), "-", lw=0.8, label=f"{d}: C={C:.2f}, δ={delta:.2f}")
    ax[2].plot(1 / aa, k4s / aa**4, mk, label=d)
    xx = np.linspace(0, 1 / aa[sel].min(), 50)
    ax[2].plot(xx, np.polyval(q, xx), "-", lw=0.8)
ax[0].set_xlabel(r"$(r/R_{min})^2$"); ax[0].set_ylabel(r"$k_4(R_{min})/a_{area}^4$"); ax[0].legend(fontsize=6, ncol=2)
ax[1].set_xlabel(r"$a_{area}/a_0$"); ax[1].set_ylabel(r"$k_4^{1/4}$"); ax[1].legend(fontsize=7)
ax[2].axhline(6, color="k", ls="--", lw=0.8); ax[2].set_xlim(left=0)
ax[2].set_xlabel(r"$a_0/a_{area}$"); ax[2].set_ylabel(r"$k_4/a_{area}^4$"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"results/f2_radius_L{L}.png", dpi=150)
json.dump(out, open(f"results/f2_summary_L{L}.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "fits"}, indent=2))
