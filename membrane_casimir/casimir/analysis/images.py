"""Somas de imagens periódicas S_p(R, L) = sum_n |R + n1 L e1 + n2 L e2|^{-p}."""
import numpy as np


def image_sum(Rvec, lat, p=4, n_max=6):
    Rvec = np.atleast_2d(Rvec)
    n = np.arange(-n_max, n_max + 1)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    shifts = (n1.ravel()[:, None] * lat.L * lat.e1 + n2.ravel()[:, None] * lat.L * lat.e2)
    v = Rvec[:, None, :] + shifts[None]
    r2 = np.einsum("abk,abk->ab", v, v)
    with np.errstate(divide="ignore"):
        t = np.where(r2 > 1e-12, r2 ** (-p / 2), 0.0)
    return t.sum(axis=1)
