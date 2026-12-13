"""F6d — decomposição de ⟨H₄⟩_R para fixar os contratermos sem ajuste.

⟨H₄⟩_R − uniforme = Lin + Quad_borda + Quad_longe   (ver casimir.oneloop.decompose)
 • Lin: ⟨H₂,ef⟩_R com o operador efetivo da autoenergia (inclui a tensão induzida ρ).
 • Quad_borda: f₂(δc) a até ℓ = 3a₀ da borda dos discos  -> candidato a contratermo de borda (γ).
 • Quad_longe: f₂(δc) no resto  -> interferência não local (física).
Para cada parte: D(R) = X(R) − X(2R) e Â = −R²D/(0,75 a_ef⁴).
Uso: python f6d_decomposition.py L r1 r2 ...
"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, decompose

L = int(sys.argv[1]); radii = [float(x) for x in sys.argv[2:]]
lat = TriangularLattice(L); ol = OneLoop(lat); c0 = ol.uniform_cov()
rho = 0.5 * lat.A_cell * (0.5 * c0["a", "a"] + 2 * (c0["tx", "gx"] + c0["ty", "gy"]))
path = f"results/f6d_L{L}.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {"L": L, "rho": rho, "radii": {}}
for r in radii:
    t0 = time.time()
    n = ol.prepare(r); a = float(np.sqrt(n * lat.A_cell / np.pi) - 0.75)
    Rs = [R for R in (16, 22, 32, 45, 64, 90) if R >= 3.5 * r and 2 * R <= L // 2]
    vals = {x: decompose(ol, int(x)) for x in sorted(set(Rs + [2 * R for R in Rs]))}
    rec = dict(n_sites=n, a_ef=a, R=Rs)
    for key in ("lin", "quad_edge", "quad_far", "total", "gg", "tilt"):
        D = np.array([vals[R][key] - vals[2 * R][key] for R in Rs])
        rec["D_" + key] = D.tolist()
    rec["D_lin_minus_rho_gg"] = (np.array(rec["D_lin"]) - rho * np.array(rec["D_gg"])).tolist()
    out["radii"][str(r)] = rec
    json.dump(out, open(path, "w"), indent=1, default=float)
    Rv = np.array(Rs, float); f = lambda k: (-np.array(rec[k]) * Rv**2 / (0.75 * a**4)).round(4).tolist()
    print(f"r={r} R={Rs} Â: lin−ρgg={f('D_lin_minus_rho_gg')} edge={f('D_quad_edge')} far={f('D_quad_far')} "
          f"[{time.time()-t0:.0f}s]", flush=True)
