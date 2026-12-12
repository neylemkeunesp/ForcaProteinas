"""Motor exato: F = (1/2) kBT ln det (P^T M P) + const."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from sksparse.cholmod import cholesky as _cholesky
    HAS_CHOLMOD = True
except ImportError:  # pragma: no cover
    HAS_CHOLMOD = False

from ..constraints import projection
from ..operators import stiffness


def logdet_spd(A: sp.spmatrix) -> float:
    A = sp.csc_matrix(A)
    if HAS_CHOLMOD:
        return float(_cholesky(A).logdet())
    lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                   options={"SymmetricMode": True})
    d = lu.U.diagonal()
    if np.any(d <= 0):
        raise np.linalg.LinAlgError("matriz não é positiva definida")
    return float(np.sum(np.log(d)))


def free_energy(lat, centers, radius, bc="free", M=None, kappa=1.0, sigma=0.0, kBT=1.0):
    if M is None:
        M = stiffness(lat, kappa, sigma)
    P, n_sites = projection(lat, centers, radius, bc)
    return 0.5 * kBT * logdet_spd(P.T @ M @ P), n_sites


def pair_scan(lat, radius, direction="e1", bc="free", s_min=None, s_max=None, M=None, **kw):
    """F(R) para a segunda inclusão em s * (vetor da rede), s = s_min..s_max."""
    if M is None:
        M = stiffness(lat, kw.get("kappa", 1.0), kw.get("sigma", 0.0))
    step = np.linalg.norm(lat.lattice_vector(direction, 1))
    if s_min is None:
        s_min = int(np.floor(2 * radius / step)) + 1
    if s_max is None:
        # maior separação ao longo da direção dentro da imagem mínima
        s_max = lat.L // 2 if direction == "e1" else lat.L // 3
    out = []
    for s in range(s_min, s_max + 1):
        Rv = lat.lattice_vector(direction, s)
        try:
            F, _ = free_energy(lat, [np.zeros(2), Rv], radius, bc, M=M)
        except ValueError:
            continue
        out.append((np.linalg.norm(Rv), F, Rv))
    R = np.array([o[0] for o in out]); F = np.array([o[1] for o in out])
    Rvec = np.array([o[2] for o in out])
    return R, F, Rvec
