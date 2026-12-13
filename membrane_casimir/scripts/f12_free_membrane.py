"""F12a — MC de Helfrich não linear na membrana livre: renormalização de tensão e de κ.

Contratermo σ_ct (unidades k_BT/a₀²) na forma gaussiana; a um laço σ_ind = −0,906 k_BT/a₀² (independente de κ).
Mede S(k) = ⟨|h_k|²⟩ e ajusta 1/(S A_c|λ|) = κ_R|λ| + σ_R nos modos com |λ| < 0,6.
Uso: python f12_free_membrane.py L eps n_sweeps ct1 ct2 ...   Saída: results/f12_free.json
"""
import json, sys, time
import numpy as np
from casimir.lattice import TriangularLattice
from casimir.nonlinear import NonlinearHelfrich
from casimir.solvers.hmc import FourierMass, HMC
from casimir.operators import laplacian_eigenvalues

L, epsT, nsw = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); cts = [float(x) for x in sys.argv[4:]]
lat = TriangularLattice(L); kap = 1 / epsT; A = lat.A_cell; lam = laplacian_eigenvalues(L); x = np.abs(lam)
path = "results/f12_free.json"
try:
    out = json.load(open(path))
except FileNotFoundError:
    out = {}
for ct in cts:
    t0 = time.time()
    m = NonlinearHelfrich(lat, kappa=kap, sigma_ct=ct); hmc = HMC(m.energy, m.grad, FourierMass(lat, kappa=kap), eps=0.15, n_leap=10, seed=7)
    h = np.zeros(lat.N); S = []
    for it in range(nsw):
        h = hmc.step(h)
        if it >= 300:
            S.append(np.abs(np.fft.fft2(h.reshape(L, L), norm="ortho")) ** 2)
    S = np.array(S); nb = 10; Sb = S[: len(S) // nb * nb].reshape(nb, -1, L, L).mean(1)
    mk = (x > 0) & (x < 0.6)
    def fit(Sm):
        y = 1 / (Sm[mk] * A * x[mk]); return np.polyfit(x[mk], y, 1)
    c = fit(S.mean(0)); cb = np.array([fit(s) for s in Sb])
    err = cb.std(0) * np.sqrt(nb - 1) / np.sqrt(nb) * np.sqrt(nb)  # jackknife-like crude
    rec = dict(L=L, eps=epsT, ct=ct, acc=hmc.acceptance, kappaR_over_kappa=c[0] / kap, sigmaR=c[1],
               err_kappa=cb[:, 0].std() / np.sqrt(nb) / kap, err_sigma=cb[:, 1].std() / np.sqrt(nb), n=len(S))
    out[f"{L}/{epsT:g}/{ct:g}"] = rec
    json.dump(out, open(path, "w"), indent=1)
    print(f"L={L} ε={epsT} ct={ct:.3f} acc={rec['acc']:.2f} κ_R/κ={rec['kappaR_over_kappa']:.3f}±{rec['err_kappa']:.3f} "
          f"σ_R={rec['sigmaR']:.4f}±{rec['err_sigma']:.4f} [{time.time()-t0:.0f}s]", flush=True)
