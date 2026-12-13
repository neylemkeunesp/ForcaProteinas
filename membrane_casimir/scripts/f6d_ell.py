"""F6d — dependência da parte "longe" (interferência) com a largura ℓ da faixa de borda.
Se Â_far(ℓ) → 0 quando ℓ cresce, a cauda R⁻² inteira está presa à borda (contratermo local).
Uso: python f6d_ell.py L r1 r2 ..."""
import json, sys
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.oneloop import OneLoop, decompose
L = int(sys.argv[1]); radii = [float(x) for x in sys.argv[2:]]
lat = TriangularLattice(L); ol = OneLoop(lat)
ells = (1, 2, 3, 6, 12, 24)
out = {}
for r in radii:
    n = ol.prepare(r); a = float(np.sqrt(n * lat.A_cell / np.pi) - 0.75)
    Rs = [R for R in (45, 64, 90) if R >= 3.5 * r]
    vals = {x: decompose(ol, int(x), extra_ells=ells) for x in sorted(set(Rs + [2 * R for R in Rs]))}
    rec = {"a_ef": a, "R": Rs}
    for e in ells:
        k = f"quad_far_ell{e:g}"
        D = np.array([vals[R][k] - vals[2 * R][k] for R in Rs])
        rec[k] = (-D * np.array(Rs, float) ** 2 / (0.75 * a**4)).tolist()
    out[str(r)] = rec
    print(r, {e: np.round(rec[f'quad_far_ell{e:g}'], 4).tolist() for e in ells}, flush=True)
json.dump(out, open(f"results/f6d_ell_L{L}.json", "w"), indent=1)
