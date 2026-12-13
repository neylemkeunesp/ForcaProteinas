"""F9 — tensão σ = κ/ξ² como regulador físico do infravermelho.

Para (L, ξ, r): ρ(ξ) da autoenergia, γ(ξ) do disco isolado (módulo de inclinação induzido, sem ajuste), e no par
D_X(R) = X(R) − X(2R) para X = ⟨H₄⟩ (com −σ|∇h|⁴/8), Σ⟨|∇h|²⟩, ⟨|n|²⟩ e a energia livre gaussiana F_G.
Interação renormalizada: D_ren = D_total − ρ D_gg − γ D_tilt.  c₁(R; ξ) = 6 D_ren / D_G.
Uso: python f9_tension.py L xi r   Saída: results/f9_tension.json (chave "L/xi/r").
"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.solvers.green import GreenSolver
from casimir.oneloop import OneLoop, decompose, single_disc_tilt, rho_selfenergy

L, xi, r = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
sigma = xi**-2
lat = TriangularLattice(L); t0 = time.time()
ol = OneLoop(lat, sigma=sigma); rho = rho_selfenergy(ol)
tilt = single_disc_tilt(ol, r, rho)
n = ol.prepare(r); a = float(np.sqrt(n * lat.A_cell / np.pi) - 0.75)
Rs = [R for R in (12, 16, 22, 32, 45, 64, 90, 128) if R >= 3 * r and 2 * R <= L // 2]
allR = sorted(set(Rs + [2 * R for R in Rs]))
vals = {R: decompose(ol, R) for R in allR}
gs = GreenSolver(lat, sigma=sigma)
_, FG, _, _ = gs.free_energy_pair(r, allR)
FG = dict(zip(allR, FG))
rec = dict(L=L, xi=xi, sigma=sigma, r=r, a_ef=a, n_sites=n, rho=rho, gamma=tilt["gamma"], K_G=tilt["K_G"], R=Rs)
for key in ("total", "gg", "tilt", "lin", "quad_edge", "quad_far"):
    rec["D_" + key] = [vals[R][key] - vals[2 * R][key] for R in Rs]
rec["D_G"] = [FG[R] - FG[2 * R] for R in Rs]
Dren = np.array(rec["D_total"]) - rho * np.array(rec["D_gg"]) - rec["gamma"] * np.array(rec["D_tilt"])
rec["D_ren"] = Dren.tolist()
rec["c1_ratio"] = (6 * Dren / np.array(rec["D_G"])).tolist()
path = "results/f9_tension.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {}
out[f"{L}/{xi:g}/{r:g}"] = rec
json.dump(out, open(path, "w"), indent=1, default=float)
Rv = np.array(Rs, float)
print(f"L={L} ξ={xi:g} r={r:g} ρ={rho:.5f} γ={rec['gamma']:.4f} K_G={rec['K_G']:.3f} [{time.time()-t0:.0f}s]")
print("  R      ", Rs)
print("  Â antes ", np.round(-(np.array(rec['D_total']) - rho * np.array(rec['D_gg'])) * Rv**2 / (0.75 * a**4), 4).tolist())
print("  Â depois", np.round(-Dren * Rv**2 / (0.75 * a**4), 5).tolist())
print("  c1(R)   ", np.round(rec["c1_ratio"], 2).tolist())
