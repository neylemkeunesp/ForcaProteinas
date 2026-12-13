"""F11 — origem do fator ¾: no par, C_livre = C_fixa + S (S: modo mole das 4 inclinações).
D_X(R) = X(R) − X(2R) para X = T_fix, T_mix, T_soft; cada um projetado em D_tilt = Δ tr K⁻¹ e D_G (R⁻⁴).
Uso: python f11_soft_split.py L xi r   Saída: results/f11_soft_split.json"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.solvers.green import GreenSolver
from casimir.oneloop import OneLoop, pair_soft_split, rho_selfenergy

L, xi, r = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
lat = TriangularLattice(L); ol = OneLoop(lat, sigma=xi**-2); rho = rho_selfenergy(ol)
Rs = [R for R in (12, 16, 22, 32, 45, 64, 90, 128) if R >= 3 * r and 2 * R <= L // 2]
allR = sorted(set(Rs + [2 * R for R in Rs])); t0 = time.time()
v = {R: pair_soft_split(ol, r, R, rho) for R in allR}
_, FG, _, _ = GreenSolver(lat, sigma=xi**-2).free_energy_pair(r, allR); FG = dict(zip(allR, FG))
D = lambda k: np.array([v[R][k] - v[2 * R][k] for R in Rs])
Dt = D("trKinv"); DG = np.array([FG[R] - FG[2 * R] for R in Rs]); Rv = np.array(Rs, float)
m = Rv >= 16
rec = dict(L=L, xi=xi, r=r, rho=rho, R=Rs, D_tilt=Dt.tolist(), D_G=DG.tolist(),
           K_single_like=[v[R]["K"][0][0] for R in Rs])
for k in ("A", "B1", "B2", "P3like", "quartic", "total"):
    y = D(k); c, *_ = np.linalg.lstsq(np.column_stack([Dt[m], DG[m]]), y[m], rcond=None)
    rec["D_" + k] = y.tolist(); rec["gamma_" + k] = float(c[0]); rec["c1_" + k] = float(6 * c[1])
    rec["ratio_" + k] = (y / Dt).tolist()
path = "results/f11_soft_split.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {}
out[f"{L}/{xi:g}/{r:g}"] = rec
json.dump(out, open(path, "w"), indent=1, default=float)
print(f"L={L} ξ={xi:g} r={r:g} [{time.time()-t0:.0f}s]")
for k in ("A", "B1", "B2", "P3like", "quartic", "total"):
    print(f"  {k:7s} γ-proj={rec['gamma_'+k]:8.4f}  D/D_tilt={np.round(rec['ratio_'+k], 3).tolist()}")
