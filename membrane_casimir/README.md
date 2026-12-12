# casimir — forças de Casimir entre inclusões rígidas em membranas fluidas

Membrana de Helfrich (Monge gauge, quadrática) em rede triangular L×L com PBC; inclusões = discos
rígidos (altura e inclinação livres, inclinação fixa ou presos).

## Motores
- `casimir/solvers/green.py` — **exato via função de Green (FFT)**. F(R) = ½ ln det(QᵀGQ), Q = complemento
  dos modos rígidos nos discos. ~1000× mais rápido que o log-det esparso; L = 2048 em segundos.
- `casimir/solvers/exact.py` — exato via ½ ln det(PᵀMP) esparso (CHOLMOD se houver, senão SuperLU).
  Serve de referência: os testes exigem que os dois motores concordem.
- `casimir/solvers/mc.py` — Metropolis local (Numba) e amostrador exato em Fourier (membrana livre).

## Uso
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"          # opcional: brew install suite-sparse && pip install -e ".[cholmod]"
pytest -q                         # 22 testes
python scripts/f1_free_membrane.py        # ~1 min
python scripts/f2_radius_calibration.py   # ~2 min (L = 2048)
```

## Resultados (12/12/2026)
**F1 – membrana livre** (`results/f1_summary.json`)
- Dispersão: −λ(k)/k² − 1 < 2,5·10⁻³ para k a₀ < 0,2.
- MC local, L = 16: β⟨H⟩ = 127,51 ± 0,06 (alvo (N−1)/2 = 127,5); ⟨|h_k|²⟩κA_cλ_k²/k_BT = 0,999 (dispersão 0,050 ≈ 1/√400).
- Tempo de relaxação do modo mais lento τ ∝ L^3,6 (≈ L⁴): motiva HMC/aceleração de Fourier na F4/F6.

**F2 – raio efetivo e C** (`results/f2_summary_L2048.json`, `results/f2_radius_L2048.png`)
- Ajuste F = −k₄ S₄(R) + c com soma de imagens 2D, extrapolado em (r/R_min)² → 0, r/a₀ = 2…16.
- k₄ = C (a_area − δ)⁴ com a_area = √(n A_c/π):
  - 0°: C = 6,07 ± 0,03, δ = 0,75 a₀;  30°: C = 6,06 ± 0,03, δ = 0,75 a₀ (isotropia ok).
  - Extrapolação alternativa k₄/a_area⁴ em 1/a → 0: C = 5,95 / 5,93.
  - ⇒ **C = 6,0 ± 0,1**, o valor contínuo para discos rígidos livres em membrana sem tensão.
- Lição: o ajuste ingênuo com o raio nominal (protótipo original: C ≈ 2,7 em r = 2) erra por um fator ~2;
  a correção é O(δ/a) e exige r/a₀ ≳ 10 ou a extrapolação acima.
