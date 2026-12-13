"""F6b — limite contínuo da cauda R⁻² da correção a um laço.

Para cada r, mede D(R) = V₁(R) − V₁(2R) (V₁ = ⟨H₄⟩ − ρ Σ⟨|∇h|²⟩, ρ = tensão induzida da autoenergia)
e a amplitude Â = −R² D/(0,75 a_ef⁴). Se a cauda R⁻² for artefato de rede, Â → 0 quando a₀/a_ef → 0.
Também guarda as partes H₄ e gg separadas e D_tilt = Δ(⟨|n₁|²⟩+⟨|n₂|²⟩) (estrutura de contratermo de borda).
Uso: python f6b_continuum_limit.py L r1 r2 ...
"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop

L = int(sys.argv[1]); radii = [float(x) for x in sys.argv[2:]]
lat = TriangularLattice(L); ol = OneLoop(lat); c0 = ol.uniform_cov()
rho = 0.5 * lat.A_cell * (0.5 * c0["a", "a"] + 2 * (c0["tx", "gx"] + c0["ty", "gy"]))
path = f"results/f6b_L{L}.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {"L": L, "rho": rho, "radii": {}}
for r in radii:
    t0 = time.time()
    n = ol.prepare(r); a = float(np.sqrt(n * lat.A_cell / np.pi) - 0.75)
    Rs = [R for R in (16, 22, 32, 45, 64, 90) if R >= 3.5 * r and 2 * R <= L // 2]
    vals = {}
    for x in sorted(set(Rs + [2 * R for R in Rs])):
        h4, gg = ol.free_energy_correction(int(x))
        vals[x] = (h4, gg, ol.tilt_variance(int(x)))
    rec = dict(n_sites=n, a_ef=a, R=Rs)
    for name, f in (("H4", lambda v: v[0]), ("gg", lambda v: v[1]), ("ren", lambda v: v[0] - rho * v[1]),
                    ("tilt", lambda v: v[2])):
        D = np.array([f(vals[R]) - f(vals[2 * R]) for R in Rs])
        rec["D_" + name] = D.tolist()
        rec["Ahat_" + name] = (-D * np.array(Rs) ** 2 / (0.75 * a**4)).tolist()
    out["radii"][str(r)] = rec
    json.dump(out, open(path, "w"), indent=1)
    print(f"L={L} r={r} n={n} a_ef={a:.3f} R={Rs} Ahat_ren={np.round(rec['Ahat_ren'],4).tolist()} "
          f"Ahat_H4={np.round(rec['Ahat_H4'],4).tolist()} [{time.time()-t0:.0f}s]", flush=True)
