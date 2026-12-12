"""F3 — potencial de par com o motor de Green: FSS, termo R^-6 e condições de contorno.

A) Colapso: f(u) = L^4 [F(R,L) - F(L/2,L)] / a_ef^4 vs u = R/L, r = 8, L = 128..1024.
   Previsão contínua (só R^-4 + imagens): -C L^4 [S4(R) - S4(L/2)].
B) Ordem seguinte, estimador local sem constante (L = 4096): k6/(k4 a_ef^2).
C) bc = free / tilt_fixed / pinned, r = 8, L = 4096.
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from casimir.lattice import TriangularLattice
from casimir.solvers.green import GreenSolver
from casimir.analysis.images import image_sum

C_F2, DELTA_F2 = 6.0, 0.75
out = {}


def a_ef(n, lat):
    return np.sqrt(n * lat.A_cell / np.pi) - DELTA_F2


# ---------- A) FSS ----------
r = 8.0
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
out["A"] = {}
for L in (128, 192, 256, 384, 512, 768, 1024):
    lat = TriangularLattice(L); gs = GreenSolver(lat)
    s = np.arange(int(2 * r) + 1, L // 2 + 1)
    R, F, Rv, n = gs.free_energy_pair(r, s)
    a = a_ef(n, lat)
    S4 = image_sum(Rv, lat, 4)
    u = R / L
    f = L**4 * (F - F[-1]) / a**4
    th = -C_F2 * L**4 * (S4 - S4[-1])
    ax[0].semilogy(u[:-1], -f[:-1], ".", ms=2, label=f"L={L}")
    out["A"][L] = dict(a_ef=a, f_at_u_0p25=float(np.interp(0.25, u, f)),
                       theory_at_u_0p25=float(np.interp(0.25, u, th)))
uu = np.linspace(0.04, 0.5, 200)
lat = TriangularLattice(1000)
S4c = image_sum(np.outer(uu * 1000, lat.e1), lat, 4)
ax[0].semilogy(uu[:-1], C_F2 * 1000**4 * (S4c - S4c[-1])[:-1], "k-", lw=1, label=r"$6\,[S_4(u)-S_4(1/2)]$")
ax[0].set_xlabel(r"$u=R/L$"); ax[0].set_ylabel(r"$-L^4\,\Delta F/(k_BT\,a_{ef}^4)$")
ax[0].legend(fontsize=6); ax[0].set_title(f"A) colapso FSS, r={r:g}")

# ---------- B) R^-6 ----------
# Estimador local, sem a constante aditiva c: entre vizinhos R_i, R_{i+1},
#   k4_loc = -(F_{i+1}-F_i)/(S4_{i+1}-S4_i) = k4 + k6 g_i,  g_i = (S6_{i+1}-S6_i)/(S4_{i+1}-S4_i).
# (O ajuste global F = -k4 S4 - k6 S6 - k8 S8 + c mostrou-se degenerado com c e foi descartado.)
L = 4096; lat = TriangularLattice(L); gs = GreenSolver(lat)
out["B"] = {}
for r in (4, 6, 8, 10, 12):
    s = np.arange(int(2 * r) + 1, int(30 * r))
    R, F, Rv, n = gs.free_energy_pair(float(r), s)
    a = a_ef(n, lat)
    S4, S6 = image_sum(Rv, lat, 4), image_sum(Rv, lat, 6)
    k4loc = -np.diff(F) / np.diff(S4)
    g = np.diff(S6) / np.diff(S4)
    Rm = 0.5 * (R[1:] + R[:-1])
    m = Rm >= 5 * r
    A = np.column_stack([np.ones(m.sum()), g[m], g[m] ** 2])
    (k4, k6, k8), *_ = np.linalg.lstsq(A, k4loc[m], rcond=None)
    out["B"][r] = dict(a_ef=a, C4=k4 / a**4, k6_over_k4a2=k6 / (k4 * a**2))
    ax[1].plot(g[m] * a**2, k4loc[m] / a**4, ".", ms=2, label=f"r={r}")
ax[1].axhline(6, color="k", ls="--", lw=0.8)
ax[1].set_xlim(left=0); ax[1].set_ylim(5.5, 7.5)
ax[1].set_xlabel(r"$a_{ef}^2\,\Delta S_6/\Delta S_4 \;(\approx \frac{3}{2} a_{ef}^2/R^2)$")
ax[1].set_ylabel(r"$k_4^{loc}/a_{ef}^4$"); ax[1].legend(fontsize=7); ax[1].set_title("B) estimador local, L=4096")
big = [v for k, v in out["B"].items() if k >= 8]
out["B"]["C4_mean_r>=8"] = float(np.mean([v["C4"] for v in big]))
out["B"]["k6_over_k4a2_mean_r>=8"] = float(np.mean([v["k6_over_k4a2"] for v in big]))

# ---------- C) condições de contorno ----------
r = 8.0
s = np.arange(int(2 * r) + 1, 600)
out["C"] = {}
for bc, mk in (("free", "o"), ("tilt_fixed", "s"), ("pinned", "^")):
    R, F, Rv, n = gs.free_energy_pair(r, s, "e1", bc)
    V = F - F[-1]
    ax[2].plot(R, V, mk, ms=2, label=bc)
    # expoente efetivo local de |dF/dR|
    dF = np.gradient(F, R)
    p_eff = -np.gradient(np.log(np.abs(dF)), np.log(R))
    out["C"][bc] = dict(V_at_R=dict(zip([20, 40, 80, 160], [float(np.interp(x, R, V)) for x in (20, 40, 80, 160)])),
                        force_exponent_eff=dict(zip([40, 80, 160], [float(np.interp(x, R, p_eff)) for x in (40, 80, 160)])))
    if bc == "pinned":
        # teste de ln ln: V vs ln ln(R/r)
        x = np.log(np.log(R / r)); m = R > 3 * r
        out["C"]["pinned"]["slope_vs_lnln"] = float(np.polyfit(x[m], F[m], 1)[0])
ax[2].set_xscale("log"); ax[2].minorticks_off(); ax[2].set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"]); ax[2].set_xlabel(r"$R/a_0$"); ax[2].set_ylabel(r"$[F(R)-F(R_{max})]/k_BT$"); ax[2].legend(fontsize=7)
ax[2].set_title("C) condições de contorno, r=8")
fig.tight_layout(); fig.savefig("results/f3_pair_potential.png", dpi=150)
json.dump(out, open("results/f3_summary.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=1, default=float))
