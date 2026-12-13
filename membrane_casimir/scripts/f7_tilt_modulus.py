"""F7 — condição de renormalização do disco isolado.

Γ(n) = energia livre a um laço do disco isolado com inclinação imposta n (deformações nulas, altura livre).
O termo ½K₁|n|² induzido por ⟨H₄⟩ (menos a tensão ρ da autoenergia) é um módulo de inclinação gerado no UV.
Condição física: módulo renormalizado nulo  ->  contratermo −γ|n|² com γ = ΔΓ/|n|² (sem ajuste).
Uso: python f7_tilt_modulus.py L r1 r2 ...   Saída: results/f7_tilt_L{L}.json
"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, single_disc_tilt

L = int(sys.argv[1]); radii = [float(x) for x in sys.argv[2:]]
lat = TriangularLattice(L); ol = OneLoop(lat); c0 = ol.uniform_cov()
rho = 0.5 * lat.A_cell * (0.5 * c0["a", "a"] + 2 * (c0["tx", "gx"] + c0["ty", "gy"]))
path = f"results/f7_tilt_L{L}.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {"L": L, "rho": rho, "radii": {}}
for r in radii:
    t0 = time.time()
    rec = single_disc_tilt(ol, r, rho)
    rec = {k: float(v) for k, v in rec.items()}
    out["radii"][str(r)] = rec
    json.dump(out, open(path, "w"), indent=1)
    print(r, {k: round(v, 4) for k, v in rec.items()}, f"[{time.time()-t0:.0f}s]", flush=True)
