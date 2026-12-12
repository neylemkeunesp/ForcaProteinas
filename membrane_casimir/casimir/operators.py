"""Operadores discretos: Laplaciano Delta_d e matriz de rigidez M.

Delta_d h_i = 2/(3 a0^2) * sum_j (h_j - h_i)   (consistente com o contínuo na rede triangular)
H = (1/2) h^T M h,  M = A_c [ kappa Delta_d^T Delta_d - sigma Delta_d ]
"""
import numpy as np
import scipy.sparse as sp

from .lattice import TriangularLattice


def laplacian(lat: TriangularLattice) -> sp.csr_matrix:
    N, p = lat.N, 2.0 / (3.0 * lat.a0**2)
    nb = lat.neighbor_table()
    rows = np.concatenate([np.arange(N), np.repeat(np.arange(N), 6)])
    cols = np.concatenate([np.arange(N), nb.ravel()])
    data = np.concatenate([np.full(N, -6.0 * p), np.full(6 * N, p)])
    return sp.csr_matrix((data, (rows, cols)), shape=(N, N))


def stiffness(lat: TriangularLattice, kappa: float = 1.0, sigma: float = 0.0) -> sp.csc_matrix:
    D = laplacian(lat)
    M = kappa * (D.T @ D)
    if sigma:
        M = M - sigma * D  # -Delta_d é positivo semidefinido
    return (lat.A_cell * M).tocsc()


def laplacian_eigenvalues(L: int, a0: float = 1.0) -> np.ndarray:
    """Autovalores analíticos de Delta_d, indexados por (m, n): theta1 = 2 pi m/L, theta2 = 2 pi n/L."""
    t = 2 * np.pi * np.arange(L) / L
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    return 4.0 / (3.0 * a0**2) * (np.cos(t1) + np.cos(t2) + np.cos(t1 - t2) - 3.0)


def wavevectors(lat: TriangularLattice) -> np.ndarray:
    """|k| para cada modo (m, n), na primeira zona de Brillouin."""
    L = lat.L
    b = 2 * np.pi * np.linalg.inv(np.column_stack([lat.e1, lat.e2])).T  # b_i . e_j = 2 pi delta_ij
    m = np.fft.fftfreq(L) * L
    M_, N_ = np.meshgrid(m, m, indexing="ij")
    k = (M_[..., None] * b[:, 0] + N_[..., None] * b[:, 1]) / L
    return np.linalg.norm(k, axis=-1)
