"""F13 — par de discos até ordem ε² exata (Wick com covariância densa).

Unidades κ = k_BT = 1; ordem n escala com εⁿ. Para cada R (e 2R) calcula:
  X1 = ⟨H₄⟩ + ⟨H_ct1⟩ (σ₁ fixado pela autoenergia uniforme: tensão nula a um laço)
  gg = Σ⟨|g|²⟩,  tilt = ⟨|n₁|²⟩ + ⟨|n₂|²⟩ (g nos centros),  F_G (log-det)
  X2 = ⟨H₆⟩ − ½ Var(H₄ + H_ct1 + γ₁|n|²),  com γ₁ do ajuste de primeira ordem (contratermo de inclinação)
Uso: python f13_twoloop_pair.py L r R1 R2 ...   Saída: results/f13_L{L}_r{r}.json
"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.twoloop import TwoLoop
from casimir.nonlinear import disc_constraints
from casimir.solvers.green import GreenSolver

L, r = int(sys.argv[1]), float(sys.argv[2]); Rs = [int(x) for x in sys.argv[3:]]
lat = TriangularLattice(L)
free = TwoLoop(lat)
Mu = free.selfenergy_kernel(0.0)
sigma1 = -2 * Mu["gx", "gx"][0] / lat.A_cell                 # contratermo: tensão nula a um laço
allR = sorted(set(Rs + [2 * R for R in Rs]))
path = f"results/f13_L{L}_r{r:g}.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {"L": L, "r": r, "sigma1": sigma1, "first": {}, "second": {}}
del free
# primeira ordem e quantidades gaussianas
tl_cache = {}
for R in allR:
    if str(R) in out["first"]:
        continue
    t0 = time.time()
    tl = TwoLoop(lat, constraints=disc_constraints(lat, [(0, 0), (R, 0)], r))
    H4, ct = tl.first_order(sigma1)
    c2 = (R % L)
    tilt = tl.c["gx", "gx"][0] + tl.c["gy", "gy"][0] + tl.c["gx", "gx"][c2 * L] + tl.c["gy", "gy"][c2 * L]
    out["first"][str(R)] = dict(X1=H4 + ct, gg=float((tl.c["gx", "gx"] + tl.c["gy", "gy"]).sum()), tilt=float(tilt),
                               H6=float(tl.h6()))
    json.dump(out, open(path, "w"), indent=1)
    print(f"R={R} 1ª ordem [{time.time()-t0:.0f}s]", flush=True)
_, FG, _, _ = GreenSolver(lat).free_energy_pair(r, allR)
for R, f in zip(allR, FG):
    out["first"][str(R)]["FG"] = float(f)
# γ₁ pelo ajuste da cauda de primeira ordem
D = lambda key, sec="first": np.array([out[sec][str(R)][key] - out[sec][str(2 * R)][key] for R in Rs])
Dt, DG, D1 = D("tilt"), D("FG"), D("X1")
(g1, c), *_ = np.linalg.lstsq(np.column_stack([Dt, DG]), D1, rcond=None)
out["gamma1"] = float(g1); out["c1"] = float(6 * c)
print(f"σ₁={sigma1:.4f}  γ₁={g1:.4f}  c₁={6*c:.3f}", flush=True)
# segunda ordem com contratermos σ₁ e γ₁
for R in allR:
    t0 = time.time()
    tl = TwoLoop(lat, constraints=disc_constraints(lat, [(0, 0), (R, 0)], r))
    ex = np.zeros(lat.N); ex[0] += g1; ex[(R % L) * L] += g1
    T2 = tl.two_line(sigma1, ex); T4 = tl.sunset()
    out["second"][str(R)] = dict(two_line=float(T2), sunset=float(T4), H6=out["first"][str(R)]["H6"],
                                 X2=float(out["first"][str(R)]["H6"] - 0.5 * (T2 + T4)))
    json.dump(out, open(path, "w"), indent=1)
    print(f"R={R} 2ª ordem [{time.time()-t0:.0f}s]", flush=True)
D2 = D("X2", "second"); Dgg = D("gg")
X = np.column_stack([Dgg, Dt, DG])
sol, *_ = np.linalg.lstsq(X, D2, rcond=None)
out["fit2"] = dict(sigma2=float(sol[0]), gamma2=float(sol[1]), c2=float(6 * sol[2]),
                   rel_resid=float(np.abs(D2 - X @ sol).max() / np.abs(D2).max()))
json.dump(out, open(path, "w"), indent=1)
print("D1", D1, "\nD2", D2, "\nDG", DG, "\nfit2", out["fit2"])
