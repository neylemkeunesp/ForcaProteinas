#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="membrane_casimir"
mkdir -p "$PROJECT_DIR"/{config,src/solvers,src/analysis,tests,notebooks}

# -----------------------------------------------------------------------------
# 1. requirements.txt
# -----------------------------------------------------------------------------
cat << 'EOF' > "$PROJECT_DIR/requirements.txt"
numpy>=1.26
scipy>=1.12
pyyaml>=6.0
matplotlib>=3.8
pytest>=8.0
# Opcional (requer SuiteSparse instalado no sistema para Cholesky esparso):
# scikit-sparse
EOF

# -----------------------------------------------------------------------------
# 2. config/params.yaml
# -----------------------------------------------------------------------------
cat << 'EOF' > "$PROJECT_DIR/config/params.yaml"
lattice:
  L_values: [24, 36, 48]
  a0: 1.0
  kappa: 1.0

inclusions:
  radius: 2.0
  pin_inclusions: false   # false = inclusões livres (altura e inclinação)

analysis:
  image_sum_nmax: 5
  min_R_over_a: 3.0
EOF

# -----------------------------------------------------------------------------
# 3. src/__init__.py e subpacotes
# -----------------------------------------------------------------------------
touch "$PROJECT_DIR/src/__init__.py" \
      "$PROJECT_DIR/src/solvers/__init__.py" \
      "$PROJECT_DIR/src/analysis/__init__.py"

# -----------------------------------------------------------------------------
# 4. src/solvers/exact_gaussian.py (Motor Exato)
# -----------------------------------------------------------------------------
cat << 'EOF' > "$PROJECT_DIR/src/solvers/exact_gaussian.py"
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from sksparse.cholmod import cholesky as cholmod_cholesky
    HAS_CHOLMOD = True
except ImportError:
    HAS_CHOLMOD = False


def triangular_lattice_coords(L: int, a0: float = 1.0):
    """Retorna as coordenadas (x, y) de uma rede triangular L x L com PBC."""
    e1 = a0 * np.array([1.0, 0.0])
    e2 = a0 * np.array([0.5, np.sqrt(3.0) / 2.0])

    i_idx, j_idx = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    coords = np.outer(i_idx.ravel(), e1) + np.outer(j_idx.ravel(), e2)
    return coords, e1, e2


def minimum_image_vectors(coords: np.ndarray, center: np.ndarray, L: int, e1: np.ndarray, e2: np.ndarray):
    """Calcula vetores de deslocamento (dx, dy) sob convenção de imagem mínima 2D."""
    T = np.column_stack([L * e1, L * e2])
    T_inv = np.linalg.inv(T)

    diff = coords - center
    frac = (T_inv @ diff.T).T
    frac -= np.round(frac)
    return (T @ frac.T).T


def build_biharmonic_matrix(L: int, kappa: float = 1.0, a0: float = 1.0) -> sp.csc_matrix:
    """Constrói M = kappa * A_celula * (Delta_d^T @ Delta_d) na rede triangular."""
    N = L * L
    rows, cols, data = [], [], []
    prefactor = 2.0 / (3.0 * a0**2)
    neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]

    for i in range(L):
        for j in range(L):
            idx = i * L + j
            rows.append(idx)
            cols.append(idx)
            data.append(-6.0 * prefactor)

            for di, dj in neighbors:
                n_idx = ((i + di) % L) * L + ((j + dj) % L)
                rows.append(idx)
                cols.append(n_idx)
                data.append(prefactor)

    Delta = sp.csc_matrix((data, (rows, cols)), shape=(N, N))
    A_cell = (np.sqrt(3.0) / 2.0) * a0**2
    return ((kappa * A_cell) * (Delta.T @ Delta)).tocsc()


def build_projection_matrix(coords, c1, c2, radius, L, e1, e2, pin_inclusions=False):
    """Constrói a matriz esparsa P tal que h = P @ q."""
    N = coords.shape[0]
    d1 = minimum_image_vectors(coords, c1, L, e1, e2)
    d2 = minimum_image_vectors(coords, c2, L, e1, e2)

    mask1 = np.linalg.norm(d1, axis=1) <= radius + 1e-9
    mask2 = np.linalg.norm(d2, axis=1) <= radius + 1e-9

    if np.any(mask1 & mask2):
        raise ValueError("As inclusões estão sobrepostas para este R e raio a.")

    free_sites = np.where(~(mask1 | mask2))[0]
    n_free = len(free_sites)

    rows = free_sites.tolist()
    cols = list(range(n_free))
    data = [1.0] * n_free

    if pin_inclusions:
        n_dof = n_free
    else:
        # Inclusão 1: h_1 = 0 (remove modo zero), inclinações livres
        for s in np.where(mask1)[0]:
            rows.extend([s, s])
            cols.extend([n_free, n_free + 1])
            data.extend([d1[s, 0], d1[s, 1]])

        # Inclusão 2: altura h_2 e inclinações livres
        for s in np.where(mask2)[0]:
            rows.extend([s, s, s])
            cols.extend([n_free + 2, n_free + 3, n_free + 4])
            data.extend([1.0, d2[s, 0], d2[s, 1]])

        n_dof = n_free + 5

    P = sp.csc_matrix((data, (rows, cols)), shape=(N, n_dof))
    return P, int(np.sum(mask1)), int(np.sum(mask2))


def logdet_spd(M_red: sp.csc_matrix) -> float:
    """Calcula ln(det(M_red)) via CHOLMOD ou fallback SuperLU."""
    if HAS_CHOLMOD:
        return float(cholmod_cholesky(M_red).logdet())
    lu = spla.splu(M_red)
    return float(np.sum(np.log(np.abs(lu.U.diagonal()))))


def periodic_image_sum_s4(R_vec: np.ndarray, L: int, e1: np.ndarray, e2: np.ndarray, n_max: int = 5) -> float:
    """Calcula S_4(R, L) = sum_{n in Z^2} 1 / |R + n1*L*e1 + n2*L*e2|^4."""
    L1, L2 = L * e1, L * e2
    s4 = 0.0
    for n1 in range(-n_max, n_max + 1):
        for n2 in range(-n_max, n_max + 1):
            vec = R_vec + n1 * L1 + n2 * L2
            r2 = np.dot(vec, vec)
            if r2 > 1e-12:
                s4 += 1.0 / (r2**2)
    return s4


def run_casimir_scan(L: int = 48, radius: float = 2.0, a0: float = 1.0, kappa: float = 1.0, pin_inclusions: bool = False):
    print(f"Solver ativo: {'CHOLMOD (Cholesky)' if HAS_CHOLMOD else 'SciPy SuperLU (LU)'}")
    print(f"Rede triangular L={L} (N={L*L} sítios), raio a={radius}, a0={a0}\n")

    coords, e1, e2 = triangular_lattice_coords(L, a0)
    M = build_biharmonic_matrix(L, kappa=kappa, a0=a0)
    c1 = np.array([0.0, 0.0])
    R_steps = list(range(int(2 * radius) + 2, L // 2 + 1, 2))

    R_vals, F_vals, S4_vals = [], [], []
    for step in R_steps:
        R_vec = step * e1
        P, _, _ = build_projection_matrix(coords, c1, R_vec, radius, L, e1, e2, pin_inclusions=pin_inclusions)
        M_red = (P.T @ M @ P).tocsc()
        F_vals.append(0.5 * logdet_spd(M_red))
        S4_vals.append(periodic_image_sum_s4(R_vec, L, e1, e2))
        R_vals.append(np.linalg.norm(R_vec))

    R_vals, F_vals, S4_vals = np.array(R_vals), np.array(F_vals), np.array(S4_vals)
    V_vals = F_vals - F_vals[-1]

    fit_mask = R_vals >= 3.0 * radius
    x_fit = (radius**4) * S4_vals[fit_mask]
    y_fit = V_vals[fit_mask]
    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    y_pred = slope * x_fit + intercept
    r2 = 1.0 - np.sum((y_fit - y_pred)**2) / np.sum((y_fit - np.mean(y_fit))**2)

    print(f"{'R':>6s} | {'V(R)/kBT':>12s} | {'a^4 * S4(R,L)':>14s} | {'V_ajuste/kBT':>12s}")
    print("-" * 54)
    for r, v, s4 in zip(R_vals, V_vals, S4_vals):
        v_model = slope * (radius**4 * s4) + intercept
        print(f"{r:6.2f} | {v:12.6e} | {radius**4 * s4:14.6e} | {v_model:12.6e}")

    print("-" * 54)
    print(f"Constante Casimir efetiva estimada (C): {-slope:.4f}")
    print(f"Qualidade do ajuste 1/R^4 com imagens 2D (R^2): {r2:.6f}")


if __name__ == "__main__":
    run_casimir_scan(L=48, radius=2.0)
EOF

# -----------------------------------------------------------------------------
# 5. tests/test_operators.py (Testes Unitários Básicos)
# -----------------------------------------------------------------------------
cat << 'EOF' > "$PROJECT_DIR/tests/test_operators.py"
import numpy as np
from src.solvers.exact_gaussian import (
    build_biharmonic_matrix,
    build_projection_matrix,
    logdet_spd,
    triangular_lattice_coords,
)


def test_biharmonic_symmetry_and_zero_mode():
    L = 12
    M = build_biharmonic_matrix(L=L, kappa=1.0, a0=1.0)
    # Simetria
    diff = (M - M.T).toarray()
    assert np.allclose(diff, 0.0, atol=1e-12)
    # Modo zero (vetor constante)
    ones = np.ones(L * L)
    assert np.allclose(M @ ones, 0.0, atol=1e-12)


def test_kappa_invariance_of_casimir_potential():
    L, radius = 24, 2.0
    coords, e1, e2 = triangular_lattice_coords(L)
    c1 = np.array([0.0, 0.0])

    def delta_F(kappa):
        M = build_biharmonic_matrix(L=L, kappa=kappa)
        P1, _, _ = build_projection_matrix(coords, c1, 6 * e1, radius, L, e1, e2)
        P2, _, _ = build_projection_matrix(coords, c1, 12 * e1, radius, L, e1, e2)
        return 0.5 * (logdet_spd((P1.T @ M @ P1).tocsc()) - logdet_spd((P2.T @ M @ P2).tocsc()))

    assert np.isclose(delta_F(1.0), delta_F(10.0), rtol=1e-10)
EOF

# -----------------------------------------------------------------------------
# 6. README.md
# -----------------------------------------------------------------------------
cat << 'EOF' > "$PROJECT_DIR/README.md"
# Membrane Casimir — Motor Exato e FSS

Simulação numérica da interação entrópica (efeito Casimir) entre inclusões rígidas em uma membrana fluida discretizada em rede triangular com PBC.

## Uso rápido

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Rodar testes de sanidade (simetria, modo zero e invariância em kappa)
pytest -v

# Executar varredura inicial V(R, L)
python3 -m src.solvers.exact_gaussian