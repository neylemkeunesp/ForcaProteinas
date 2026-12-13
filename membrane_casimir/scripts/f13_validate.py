"""F13 — validação do motor de segunda ordem contra amostragem gaussiana direta (L = 12, um disco)."""
import numpy as np, time
from casimir.lattice import TriangularLattice
from casimir.twoloop import TwoLoop, energy_terms
from casimir.nonlinear import disc_constraints
L=12; lat=TriangularLattice(L); cons=disc_constraints(lat,[(0,0)],1.5)
t=time.time(); tl=TwoLoop(lat,kappa=1.0,constraints=cons); sct=0.7
H4,ct=tl.first_order(sct); h6=tl.h6(); T2=tl.two_line(sct); T4=tl.sunset()
print("analít: <V>",H4+ct,"<H6>",h6,"Var V",T2+T4,"(2l",T2,"sun",T4,")",time.time()-t)
w,U=np.linalg.eigh(tl.C); A=U*np.sqrt(np.clip(w,0,None))
rng=np.random.default_rng(0); V=[];E6=[]
for _ in range(100000):
    h=A@rng.standard_normal(lat.N); e2,e4,e6,gg=energy_terms(lat,h,tl.sym)
    V.append(e4+0.5*lat.A_cell*sct*gg); E6.append(e6)
V=np.array(V);E6=np.array(E6); n=len(V)
print("amostra: <V>",V.mean(),"±",V.std()/np.sqrt(n)," <H6>",E6.mean(),"±",E6.std()/np.sqrt(n)," Var V",V.var(),"±",V.var()*np.sqrt(2/n)*np.sqrt(np.mean((V-V.mean())**4)/V.var()**2-1)/np.sqrt(2))
