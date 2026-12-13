# casimir — forças de Casimir entre inclusões rígidas em membranas fluidas

Membrana de Helfrich (Monge gauge, quadrática) em rede triangular L×L com PBC; inclusões = discos
rígidos (altura e inclinação livres, inclinação fixa ou presos).

## Motores
- `casimir/solvers/green.py` — **exato via função de Green (FFT)**. F(R) = ½ ln det(QᵀGQ), Q = complemento
  dos modos rígidos nos discos. ~1000× mais rápido que o log-det esparso; L = 2048 em segundos.
- `casimir/solvers/exact.py` — exato via ½ ln det(PᵀMP) esparso (CHOLMOD se houver, senão SuperLU).
  Serve de referência: os testes exigem que os dois motores concordem.
- `casimir/solvers/mc.py` — Metropolis local (Numba) e amostrador exato em Fourier (membrana livre).
- `casimir/oneloop.py` — correção não linear a um laço (O(k_BT/κ)) via Wick, com covariâncias condicionadas pela G(R).
- `casimir/solvers/hmc.py` — HMC genérico com matriz de massa (Fourier da membrana livre, ou Cholesky densa).

## Uso
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"          # opcional: brew install suite-sparse && pip install -e ".[cholmod]"
pytest -q                         # 22 testes
python scripts/f1_free_membrane.py        # ~1 min
python scripts/f2_radius_calibration.py   # ~2 min (L = 2048)
python scripts/f3_pair_potential.py       # ~1 min (L até 4096)
python scripts/f4_mc_validation.py        # ~10 min
python scripts/f6a_oneloop.py             # ~3 min
python scripts/f6b_continuum_limit.py 512 2 3 4 5 6 8 10 12 && python scripts/f6b_plot.py   # ~8 min, ~6 GB RAM
python scripts/f6c_counterterms.py        # segundos (lê f6b_L512.json)
python scripts/f6d_decomposition.py 512 2 3 4 6 8 12 && python scripts/f6d_ell.py 512 4 8 && python scripts/f6d_scheme.py   # ~10 min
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

**F3 – potencial de par** (`results/f3_summary.json`, `results/f3_pair_potential.png`)
- Colapso FSS (r = 8, L = 128…1024): L⁴ΔF/a_ef⁴ vs R/L segue 6[S₄(u) − S₄(½)] com soma de imagens 2D;
  desvio em u = ¼ cai como L⁻² (≈ 26 % em L = 128, 2 % em L = 1024): é o termo R⁻⁶.
- Estimador local sem constante aditiva, k₄^loc = −ΔF/ΔS₄ = k₄ + k₆ ΔS₆/ΔS₄ (L = 4096):
  C = 6,06 (média r = 8…12; 6,04–6,10), confirmando F2. Ordem seguinte: k₆/(k₄ a_ef²) ≈ 3,3.
  (O ajuste global F = −k₄S₄ − k₆S₆ − k₈S₈ + c é degenerado com a constante c e foi descartado.)
- Condições de contorno (r = 8): livre → força ∝ R⁻⁵ (V ∝ R⁻⁴) ✓. Inclinação fixa e disco preso:
  interação de longo alcance, de tipo logarítmico, que depende de L; expoente efetivo da força ≈ 1,8 e ≈ 1,3
  em R = 160. Comparação com a teoria contínua ainda em aberto.

**F4 – Monte Carlo × exato** (`results/f4_summary.json`, `results/f4_mc_validation.png`)
- Sistema: L = 24, r = 2, discos impostos por penalidade (K/2) hᵀC h; disco 2 de R = 6 a R = 12; HMC com massa de Fourier
  (aceitação 0,94). Referência exata no mesmo K por ln det denso; K → ∞ converge ao motor de Green (0,0295 k_BT).
- ΔF_K (K = 10): exato 0,0137; TI (8 nós de Gauss–Legendre, 6×10⁴ amostras/nó) 0,0081 ± 0,0078; BAR (11 janelas)
  −0,0003 ± 0,0075. O integrando da TI bate com o exato em todos os nós (|z| ≤ 2,4). Num teste dedicado em λ = ½ com
  4 × 4×10⁴ amostras, não há viés. Média de TI e BAR: 0,004 ± 0,005 (1,9σ do exato). Compatível, mas no limite.
- Eficiência: τ do modo mais lento em L = 24 cai de ≈ 4900 sweeps (Metropolis local) para 0,65 passo de HMC
  (≈ 6,5 avaliações de gradiente): ganho ~750× em trabalho.
- **Gargalo:** a variância do integrando (σ ≈ 2,9 k_BT, extensiva) é ~200× o sinal ΔF. TI/BAR direto entre geometrias
  não serve para medir C. Na F6, a dependência em R deve vir de (i) teoria de perturbação a um laço calculada exatamente
  (contrações de Wick com G(R) do motor de Green) e (ii) MC só para a correção além de um laço, com amostragem correlacionada
  e variáveis de controle gaussianas.

**F6a – Helfrich não linear, um laço** (`results/f6a_summary.json`, `results/f6a_oneloop.png`) — *preliminar*
- H = H_G + H₄, H₄ = (κ/2)∫[½(∇²h)²|∇h|² + ∇(∇²h)·∇h|∇h|²]; ⟨H₄⟩_R exato por Wick (validado contra amostragem
  gaussiana exata condicionada).
- Checagem: Σ⟨|∇h|²⟩/N cresce com inclinação 0,15914 em ln L (1/2π = 0,15915), ou seja, δκ/κ = −(3k_BT/4πκ) ln L
  (Peliti–Leibler) é reproduzido.
- Resultado: a correção O(ε) a V(R) **não** decai como R⁻⁴, mas como **R⁻²**, com amplitude ∝ a_ef⁴ (expoente local
  2,0 ± 0,05 em R = 16…64; L = 512). O termo de medida/tensão Σ⟨|∇h|²⟩ tem cauda universal R²D/a⁴ ≈ 2,2. Subtraindo a
  tensão induzida tirada da autoenergia da membrana livre (ρ = −0,032), sobra uma cauda R⁻² com R²D/a⁴ = 0,17, 0,15, 0,13
  para r = 2, 3, 4: diminui com r/a₀, mas não dá para dizer, com 3 raios, se ela some no limite contínuo.
- Interpretação provisória: cauda R⁻² ↔ tensão efetiva. O resultado depende da prescrição de "membrana sem tensão"
  (medida do Monge gauge, Cai–Lubensky–Nelson–Powers). Esse ponto precisa ser resolvido antes de falar em c₁.

**F6b – limite contínuo da cauda R⁻²** (`results/f6b_L512.json`, `results/f6b_fit.json`, `results/f6b_continuum_limit.png`)
- Versão em blocos (memória O(bloco·m)); L = 256 e 512 concordam em ~1 % (r = 4).
- Â = −R²D/(0,75 a_ef⁴) após o contratermo de tensão, no maior R: 0,232 (r=2), 0,202, 0,176, 0,157, 0,143, 0,123 (r=8),
  0,109 (r=10) e 0,101 (r=12). Cai monotonamente com a/a₀ e segue, num ajuste de lei de potência, Â ∝ (a₀/a)^0,46
  em quase uma década.
- Inconclusivo: a lei de potência vai a zero no contínuo, mas ajustes linear e quadrático em a₀/a deixam
  intercepto finito (0,069 e 0,051). Por análise dimensional, um R⁻² universal (sem corte) teria A ∝ a², ou seja,
  Â ∝ (a₀/a)², o que os dados excluem. O resíduo é dominado pelo corte da rede, mas decai devagar com a/a₀.

**F6c – contratermos locais** (`results/f6c_fit.json`, `results/f6c_counterterms.png`)
- Estrutura de borda: variância da inclinação dos discos, Δ⟨|n₁|²+|n₂|²⟩ ≈ −0,36 ε a²/R², universal em r.
- Ajuste global de D_⟨H₄⟩ (8 raios, 36 pontos, R ≥ 4r) com **duas constantes universais**, tensão de bulk σ_t = −0,062
  e "tensão de linha" de inclinação γ = 0,082 por unidade de perímetro, mais um termo R⁻⁴ por raio: resíduo relativo
  rms de 2,1 % (máx. 4,8 %). Só com tensão de bulk, o rms é 10 %.
- Conclusão: a cauda R⁻² é gerada por contratermos locais (bulk + borda), ou seja, é renormalização e não uma interação
  física de longo alcance. Falta coerência: o σ_t ajustado é cerca de 2× a tensão induzida da autoenergia (−0,032).
- O termo R⁻⁴ (c₁) ainda não sai com confiança: ele é da ordem do resíduo do ajuste nestes R. Para isso é preciso fixar
  σ e γ por condições de renormalização independentes (membrana livre e disco isolado), e não por ajuste.

**F6d – contratermos fixados sem ajuste** (`results/f6d_*.json`, `results/f6d_decomposition.png`)
- Decomposição exata ⟨H₄⟩_R = Lin + Quad, em que Lin = Σ∇f(c₀)·δc (autoenergia) e Quad = Σf₂(δc).
- **Tensão de bulk fixada:** Lin − ρΣ⟨|∇h|²⟩, com ρ = −0,032 da autoenergia e sem ajuste, não tem cauda R⁻²
  (Â → 0 para todos os r). A discrepância de 2× da F6c vinha de o ajuste misturar bulk e borda.
- **Toda a cauda R⁻² restante está presa à borda:** a parte de Quad fora de uma faixa de largura ℓ em volta dos discos
  vai a zero quando ℓ cresce (Â_longe = 0,052 → 0,001 de ℓ = 1 a 24, r = 4). Trata-se de um contratermo de borda, e
  a interação renormalizada não tem termo de longo alcance R⁻².
- **c₁ não fica determinado:** com um contratermo de borda γ_r Σ⟨|n|²⟩ por raio, os ajustes fecham (< 0,4 %), mas o
  coeficiente R⁻⁴ restante oscila (c₁ = 5,3; 0,2; −3,1; −3,6; −2,8; 1,3 para r = 2…12) e γ_r por perímetro cresce
  com a. A parte R⁻⁴ se mistura com a parte subdominante do operador de borda: c₁ depende do esquema e só fica
  definido com uma condição física para a inclusão (módulo de inclinação / tensão de linha renormalizados).

**F7 – condição de renormalização do disco isolado** (`scripts/f7_*.py`, `results/f7_*.json`, `results/f7_scheme.png`)
- O termo de borda γΣ|n|² é um módulo de inclinação da inclusão. Condição física: o módulo renormalizado é nulo.
- `oneloop.single_disc_tilt`: impõe a inclinação n a um disco isolado e calcula a parte de ⟨H₄⟩ − ρΣ|∇h|²
  quadrática em n. Validado contra amostragem (`tests/test_tilt.py`).
- Sem ajuste, γ(L=512) = 1,39; 2,57; 3,97; 7,39; 13,06; 24,62 para r = 2…12, contra γ_r = 1,21…25,16 ajustado
  no par (diferença de 2–14 %). Remove 95–99 % da cauda R⁻² para r ≥ 3.
- c₁ continua indeterminado. O resíduo (Â ≲ 0,008) ainda domina o termo R⁻⁴, porque γ tem uma deriva
  infravermelha: o disco inclinado tem campo distante ~ r ln r, K_G ∝ 1/ln L, e γ cresce com L. Seria preciso
  γ com precisão ~10⁻³, o que exige uma definição imune ao IR.

**F8 – disco numa coroa engastada** (`scripts/f8_*.py`, `results/f8_annulus.json/png`, `oneloop.tilt_in_annulus`)
- O anel plano externo, de largura 2,5 a₀, desacopla o interior: o resultado é idêntico em L = 128 e 256 e coincide
  com o caso periódico sem anel.
- γ(ρ_out) cresce sem patamar até ρ_out = 80 (r = 2, 4, 8, 12). As curvas γ/γ_par quase colapsam e os pontos
  periódicos (ρ_out ≈ L/2) continuam a mesma curva. As extrapolações divergem até 2×.
- Conclusão: o módulo de inclinação induzido corre com a escala IR, por causa dos modos de inclinação marginais da
  membrana sem tensão. c₁ só existe como c₁(μ). A escala física é ξ = √(κ/σ).

**F9 – tensão σ = κ/ξ² como regulador físico** (`scripts/f9_*.py`, `results/f9_*.json`, `results/f9_tension.png`)
- `OneLoop(lat, sigma=σ)`: inclui σ no gaussiano, o termo quártico −σ|∇h|⁴/8 e a autoenergia
  (`rho_selfenergy`). Validado contra amostragem com σ = 0,2. O gaussiano reproduz −6a⁴/R⁴ para R ≪ ξ.
- γ do disco isolado ainda corre com ξ: r = 4 dá 3,50; 3,83; 4,08; 4,19 para ξ = 16, 32, 64, 128.
- O γ que zera a cauda R⁻² no par praticamente não depende de ξ (r = 4: 4,19; 4,23; 4,24, contra 4,28 com σ = 0).
  O módulo de inclinação que entra na interação é, portanto, local. A construção com o disco isolado só o atinge
  quando ξ → ∞.
- Com a cauda removida, c₁ = −0,1 ± 1,2 (dispersão entre r = 3…8 e ξ = 16…64; extremos −1,8 e +1,9). É compatível
  com zero, e a correção ao coeficiente 6 é |c₁|ε ≲ 2ε.

**F10 – teoria contínua do módulo de inclinação** (`scripts/f10_continuum.py`, `results/f10_continuum.*`, `oneloop.tilt_decomposition`)
- Campo médio: f = A/r + B K₁(r/ξ). A membrana se co-inclina com o disco até ξ, com K_G ≈ 4πκ/Λ e
  Λ = ln(2ξ/a) − γ_E. O contínuo exato reproduz a rede a 1–3 %.
- Decomposição exata γ_disco = P1 (autoenergia − ρ) + P2 (borda, inclinação livre) + P3 (modo mole, ψψᵀ/K_G).
  P1 é ~constante, P2 converge devagar e P3 carrega a corrida em 1/Λ, tendendo a ≈ 2,5 igual para r = 4 e 6.
- γ_disco(∞) − γ_par ≈ 0,6 nos dois raios (≈ P3∞/4). Com γ_loc = P1∞ + P2∞ + ¾P3∞, o par é reproduzido a 1 %.
  O fator ¾ é empírico.

**F11 – origem do fator ¾** (`scripts/f11_soft_split.py`, `results/f11_soft_split.json`, `oneloop.pair_soft_split`)
- P3∞ é universal: 2,55; 2,55; 2,52; 2,48 para r = 3, 4, 6, 8. γ_disco(∞) − γ_par = 0,70; 0,62; 0,64 (r = 3, 4, 6),
  contra P3∞/4 ≈ 0,63. Em r = 8 o resultado é inconclusivo, porque com ξ = 32 o par ainda não está no regime assintótico.
- O argumento combinatório (o par só muda a variância das inclinações) dá fator 1. A decomposição exata no par,
  C_livre = C_fixa + S, tem partes ~20× γ que se cancelam, porque as regiões co-inclinadas se sobrepõem. O ¾ é
  efetivo e falta o problema contínuo de dois centros.

**F12 – MC de Helfrich não linear** (`casimir/nonlinear.py`, `scripts/f12_*.py`, `results/f12_free.json`, `tests/test_nonlinear.py`)
- Energia completa no gauge de Monge, com √g, curvatura média e medida g^{α/2}. O gradiente é analítico. HMC com
  massa de Fourier e discos rígidos como vínculos lineares exatos (`ConstrainedHMC`).
- A discretização natural induz a tensão σ_ind = −0,906 k_BT/a₀². É preciso o contratermo `sigma_ct`; para
  σ_R = 0 vale σ_ct ≈ 0,906 − 0,76ε (dois laços). Com isso, κ_R/κ = 1,00; 0,99; 0,96 para ε = 0,1; 0,2; 0,3 (L = 32).
- Energia livre: ΔH tem σ ≈ 3,3 k_BT por amostra (L = 64). A TI direta exigiria ~5×10⁶ amostras por nó, e
  variáveis de controle de Stein não ajudam. As rotas viáveis são a ordem ε² exata por Wick ou observáveis locais.

**F13 – ordem ε² exata por Wick** (`casimir/twoloop.py`, `scripts/f13_*.py`, `results/f13_L48_r2.json`, `tests/test_twoloop.py`)
- Discretização única com funcionais locais (a, g, Hessiana discreta): 2H = a/s − g·Hess·g/s³, expansão até H₆.
  F = F_G + ε⟨V⟩ + ε²[⟨H₆⟩ − ½⟨VV⟩_c], com termo de duas linhas e sunset calculados exatamente com a covariância
  densa. Validado contra 10⁵ amostras gaussianas.
- Par em L = 48, r = 2: c₁ = −0,39, consistente com F9. A segunda ordem é dominada pelo setor de inclinação (γ₁²
  Var|n|²) e muda de sinal em R. c₂ não é extraível nesse tamanho; falta um motor em larga escala (FFT mais posto
  baixo dos vínculos) com regulador de tensão.
