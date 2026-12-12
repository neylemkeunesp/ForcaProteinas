"""Motor exato via função de Green (FFT) — equivalente ao log-det esparso, muito mais rápido.

Para o campo gaussiano livre com covariância G = kBT M^+ (modo zero excluído), impor que h seja
um plano rígido em cada disco equivale a anular u = Q^T h, onde Q é base ortonormal do
complemento dos modos rígidos {1, x, y} restritos a cada disco. Então

    Z(R)/Z_livre  ∝  det(Q^T G Q)^{-1/2}   =>   F(R) = (1/2) kBT ln det(Q^T G Q) + const.

A constante não depende de R se as máscaras forem idênticas (R em vetores da rede).
Como Q ⟂ 1, somar uma constante a G não altera nada: usa-se g(Δ) - g(0) para evitar cancelamentos.
bc: "free" (altura+inclinação livres, base rígida {1,x,y}), "tilt_fixed" ({1}),
"pinned" (ambos os discos em h = 0: remove-se só o modo constante conjunto).
"""
import numpy as np

from ..operators import laplacian_eigenvalues


class GreenSolver:
    def __init__(self, lat, kappa=1.0, sigma=0.0, kBT=1.0):
        self.lat = lat
        L = lat.L
        lam = laplacian_eigenvalues(L, lat.a0)
        w = lat.A_cell * (kappa * lam**2 - sigma * lam)
        w[0, 0] = np.inf
        g = np.fft.ifft2(kBT / w).real          # g[di, dj] = G(r_i - r_j) com Δ = di e1 + dj e2
        self.g = g - g[0, 0]

    def _disc(self, radius):
        lat = self.lat
        L = lat.L
        rr = int(np.ceil(radius / (lat.a0 * np.sqrt(3) / 2))) + 1
        pts = []
        for i in range(-rr - rr, rr + rr + 1):
            for j in range(-rr - rr, rr + rr + 1):
                x = i * lat.e1 + j * lat.e2
                if np.linalg.norm(x) <= radius + 1e-9:
                    pts.append((i, j, x[0], x[1]))
        return np.array(pts)

    def _Q(self, d, bc):
        n = len(d)
        if bc == "free":
            B = np.column_stack([np.ones(n), d[:, 2], d[:, 3]])
        elif bc == "tilt_fixed":
            B = np.ones((n, 1))
        elif bc == "pinned":
            return np.eye(n)    # o modo constante conjunto é removido em free_energy_pair
        else:
            raise ValueError(bc)
        U, _, _ = np.linalg.svd(B, full_matrices=True)
        return U[:, B.shape[1]:]

    def free_energy_pair(self, radius, s_list, direction="e1", bc="free"):
        """F(R) para a segunda inclusão em s * (vetor da rede), s em s_list."""
        lat, L = self.lat, self.lat.L
        d = self._disc(radius)
        Q = self._Q(d, bc)
        n = len(d)
        di = d[:, 0][:, None] - d[:, 0][None, :]
        dj = d[:, 1][:, None] - d[:, 1][None, :]
        G11 = self.g[di.astype(int) % L, dj.astype(int) % L]
        A11 = Q.T @ G11 @ Q
        if bc == "pinned":
            U, _, _ = np.linalg.svd(np.ones((2 * n, 1)), full_matrices=True)
            Qp = U[:, 1:]
        step = (1, 0) if direction == "e1" else (1, 1)
        F = []
        for s in s_list:
            si, sj = s * step[0], s * step[1]
            G12 = self.g[(di + si).astype(int) % L, (dj + sj).astype(int) % L]
            A12 = Q.T @ G12 @ Q
            A = np.block([[A11, A12], [A12.T, A11]])
            if bc == "pinned":
                # discos presos na mesma altura h = 0; com G sem modo zero, isso equivale a
                # remover o vetor constante conjunto (translação global da membrana)
                A = Qp.T @ A @ Qp
            sign, ld = np.linalg.slogdet(A)
            if sign <= 0:
                raise np.linalg.LinAlgError("Q^T G Q não positiva definida (sobreposição?)")
            F.append(0.5 * ld)
        R = np.array([np.linalg.norm(lat.lattice_vector(direction, s)) for s in s_list])
        Rvec = np.array([lat.lattice_vector(direction, s) for s in s_list])
        return R, np.array(F), Rvec, n
