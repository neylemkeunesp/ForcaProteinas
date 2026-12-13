"""F12c — teste de variáveis de controle de Stein (v·∇E com ⟨⟩ conhecido) para reduzir a variância de ΔH."""
import numpy as np, time
from casimir.lattice import TriangularLattice
from casimir.nonlinear import NonlinearHelfrich, disc_constraints, ConstrainedHMC
from casimir.solvers.hmc import FourierMass
L=64; epsT=0.2; lat=TriangularLattice(L); kap=1/epsT
m=NonlinearHelfrich(lat,kappa=kap,sigma_ct=0.906-0.76*epsT); fm=FourierMass(lat,kappa=kap)
cons=disc_constraints(lat,[(0,0),(16,0)],4.0)
Bidx=[(i,v) for i,v in cons]
def Pi(v):
    out=v.copy()
    for idx,q in Bidx: out[idx]-= (v[idx]@q)*q
    return out-out.mean()
hmc=ConstrainedHMC(m,fm,cons,eps=0.12,n_leap=10,seed=5); h=np.zeros(lat.N)
Y=[];X=[]
for it in range(1000):
    h=hmc.step(h)
    if it>=150:
        g=m.grad(h); hc=h-h.mean()
        a=m._op("a",h).ravel()
        x1=hc@g                                   # ⟨⟩ = dim
        x2=Pi(a)@g                                # Stein com v = Π Δh
        x3=Pi(m._op("a",a,adj=True).ravel())@g   # v = Π ΔᵀΔ h
        gx=m._op("gx",h).ravel(); gy=m._op("gy",h).ravel(); q=gx**2+gy**2
        x4=Pi(m._op("a",q*a,adj=True).ravel())@g  # não linear
        Y.append(m.energy(h)-m.gaussian_energy(h)); X.append([x1,x2,x3,x4])
Y=np.array(Y); X=np.array(X); X=X-X.mean(0)   # (média exata conhecida em princípio; aqui só medimos a redução)
for k in range(1,5):
    c,*_=np.linalg.lstsq(X[:,:k],Y-Y.mean(),rcond=None); r=Y-Y.mean()-X[:,:k]@c
    print(k,"σ antes",Y.std(),"depois",r.std(),"fator variância",(Y.std()/r.std())**2)
