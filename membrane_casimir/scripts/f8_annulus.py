"""F8 — γ imune ao IR: disco inclinado numa coroa com borda externa engastada (anel plano de largura 2,5 a₀).
O resultado não depende de L; varre-se o raio externo ρ_out. Uso: python f8_annulus.py L r ρ1 ρ2 ...
Saída: results/f8_annulus.json  (chave r -> ρ_out -> registro)."""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, tilt_in_annulus

RHO = -0.032001576888591794            # tensão da autoenergia (F6d, L = 512)
L = int(sys.argv[1]); r = float(sys.argv[2]); ros = [float(x) for x in sys.argv[3:]]
lat = TriangularLattice(L); ol = OneLoop(lat)
path = "results/f8_annulus.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {"rho": RHO, "width": 2.5, "radii": {}}
for ro in ros:
    t0 = time.time()
    rec = tilt_in_annulus(ol, r, ro, rho=RHO); rec["L"] = L
    out["radii"].setdefault(str(r), {})[str(ro)] = rec
    json.dump(out, open(path, "w"))
    print(r, ro, L, {k: round(rec[k], 4) for k in ("gamma", "K_G", "n_constr")}, f"[{time.time()-t0:.0f}s]", flush=True)
