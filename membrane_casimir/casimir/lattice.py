"""Rede triangular L x L com condições periódicas (PBC).

Sítio (i, j) -> índice i*L + j, posição r = i e1 + j e2.
Vizinhos: ±e1, ±e2, ±(e1 - e2).
"""
import numpy as np

NEIGHBORS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)])


class TriangularLattice:
    def __init__(self, L: int, a0: float = 1.0):
        self.L, self.a0, self.N = L, a0, L * L
        self.e1 = a0 * np.array([1.0, 0.0])
        self.e2 = a0 * np.array([0.5, np.sqrt(3.0) / 2.0])
        i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
        self.ij = np.column_stack([i.ravel(), j.ravel()])
        self.coords = np.outer(i.ravel(), self.e1) + np.outer(j.ravel(), self.e2)
        self.A_cell = np.sqrt(3.0) / 2.0 * a0**2
        self._T = np.column_stack([L * self.e1, L * self.e2])
        self._Tinv = np.linalg.inv(self._T)

    def index(self, i, j):
        return (np.asarray(i) % self.L) * self.L + (np.asarray(j) % self.L)

    def neighbor_table(self) -> np.ndarray:
        """(N, 6) com os índices dos 6 vizinhos de cada sítio."""
        i, j = self.ij[:, 0], self.ij[:, 1]
        return np.stack([self.index(i + di, j + dj) for di, dj in NEIGHBORS], axis=1)

    def min_image(self, center) -> np.ndarray:
        """Vetores r - center na convenção de imagem mínima (célula romboédrica)."""
        frac = (self.coords - np.asarray(center)) @ self._Tinv.T
        frac -= np.round(frac)
        d = frac @ self._T.T
        # a célula romboédrica não é a de Wigner-Seitz: testa as imagens vizinhas
        best = d.copy()
        bn = np.einsum("ij,ij->i", d, d)
        for n1 in (-1, 0, 1):
            for n2 in (-1, 0, 1):
                if n1 == 0 and n2 == 0:
                    continue
                dd = d + n1 * self._T[:, 0] + n2 * self._T[:, 1]
                nn = np.einsum("ij,ij->i", dd, dd)
                m = nn < bn
                best[m], bn[m] = dd[m], nn[m]
        return best

    def disc_mask(self, center, radius: float):
        d = self.min_image(center)
        return np.linalg.norm(d, axis=1) <= radius + 1e-9, d

    def lattice_vector(self, direction: str, s: int) -> np.ndarray:
        if direction == "e1":
            return s * self.e1
        if direction == "e1+e2":
            return s * (self.e1 + self.e2)
        raise ValueError(direction)
