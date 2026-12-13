"""F9 — γ_disco(ξ): módulo de inclinação induzido do disco isolado com tensão σ = 1/ξ².
Uso: python f9_gamma_xi.py L xi r1 r2 ...  Saída: results/f9_gamma_xi.json (chave "L/xi" -> r -> registro)."""
import json, sys, time
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, single_disc_tilt, rho_selfenergy

L, xi = int(sys.argv[1]), float(sys.argv[2]); radii = [float(x) for x in sys.argv[3:]]
ol = OneLoop(TriangularLattice(L), sigma=xi**-2); rho = rho_selfenergy(ol)
path = "results/f9_gamma_xi.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {}
for r in radii:
    t0 = time.time(); rec = {k: float(v) for k, v in single_disc_tilt(ol, r, rho).items()}; rec["rho"] = rho
    out.setdefault(f"{L}/{xi:g}", {})[f"{r:g}"] = rec
    json.dump(out, open(path, "w"), indent=1)
    print(L, xi, r, round(rec["gamma"], 4), round(rec["K_G"], 3), f"[{time.time()-t0:.0f}s]", flush=True)
