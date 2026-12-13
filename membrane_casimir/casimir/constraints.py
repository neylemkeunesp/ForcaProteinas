"""Inclusões rígidas: h = P q.

Cada disco rígido tem 3 modos (h_alpha, n_x, n_y): h_s = h_alpha + n . d_s para s no disco.
bc = "free"       : altura e inclinação livres (h_1 = 0 remove o modo zero global)
bc = "tilt_fixed" : alturas livres, inclinação nula (h_1 = 0)
bc = "pinned"     : disco preso em h = 0
"""
import numpy as np
import scipy.sparse as sp

from .lattice import TriangularLattice


def projection(lat: TriangularLattice, centers, radius: float, bc: str = "free"):
    masks, disps = zip(*(lat.disc_mask(c, radius) for c in centers))
    occ = np.zeros(lat.N, dtype=int)
    for m in masks:
        occ += m
    if occ.max() > 1:
        raise ValueError("inclusões sobrepostas")
    free = np.where(occ == 0)[0]
    nf = len(free)
    rows, cols, data = [free], [np.arange(nf)], [np.ones(nf)]
    col = nf
    for a, (m, d) in enumerate(zip(masks, disps)):
        s = np.where(m)[0]
        modes = []
        if bc in ("free", "tilt_fixed") and a > 0:
            modes.append(np.ones(len(s)))          # altura (a primeira fica em 0)
        if bc == "free":
            modes += [d[s, 0], d[s, 1]]            # inclinações
        for v in modes:
            rows.append(s); cols.append(np.full(len(s), col)); data.append(v)
            col += 1
    P = sp.csc_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(lat.N, col))
    return P, [int(m.sum()) for m in masks]


def rigidity_penalty(lat, center, radius, bc: str = "free"):
    """Matriz C (N x N, esparsa, PSD) com hᵀ C h = soma dos quadrados do desvio de h, no disco,
    em relação ao seu ajuste rígido (projeção em {1, x, y} para bc="free"; {1} para "tilt_fixed").
    H_K = H + (K/2) hᵀ C h tende à restrição rígida quando K -> infinito."""
    import scipy.sparse as _sp
    m, d = lat.disc_mask(center, radius)
    s = np.where(m)[0]
    n = len(s)
    if bc == "free":
        B = np.column_stack([np.ones(n), d[s, 0], d[s, 1]])
    elif bc == "tilt_fixed":
        B = np.ones((n, 1))
    else:
        raise ValueError(bc)
    Qb, _ = np.linalg.qr(B)
    Pc = np.eye(n) - Qb @ Qb.T
    rows = np.repeat(s, n); cols = np.tile(s, n)
    return _sp.csr_matrix((Pc.ravel(), (rows, cols)), shape=(lat.N, lat.N))
