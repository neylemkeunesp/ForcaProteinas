"""F12b — variância e autocorrelação de ΔH = E_NL − E_G com dois discos (L = 64, r = 4, ε = 0,2)."""
import numpy as np, time
from casimir.lattice import TriangularLattice
from casimir.nonlinear import NonlinearHelfrich, disc_constraints, ConstrainedHMC
from casimir.solvers.hmc import FourierMass
L=64; epsT=0.2; lat=TriangularLattice(L); kap=1/epsT
m=NonlinearHelfrich(lat,kappa=kap,sigma_ct=0.906-0.76*epsT)
fm=FourierMass(lat,kappa=kap)
for R in (16,32):
    cons=disc_constraints(lat,[(0,0),(R,0)],4.0)
    t=time.time(); hmc=ConstrainedHMC(m,fm,cons,eps=0.12,n_leap=10,seed=3)
    h=np.zeros(lat.N); dH=[]
    for it in range(1200):
        h=hmc.step(h)
        if it>=200: dH.append(m.energy(h)-m.gaussian_energy(h))
    dH=np.array(dH); 
    # autocorrelação integrada
    x=dH-dH.mean(); ac=np.correlate(x,x,'full')[len(x)-1:]/(x@x); tau=0.5+np.sum(ac[1:50])
    print(f"R={R} acc={hmc.acceptance:.2f} <ΔH>={dH.mean():.3f} σ={dH.std():.3f} τ_int={tau:.1f} constraint viol={np.abs(hmc._B(h)).max():.1e} [{time.time()-t:.0f}s]")
