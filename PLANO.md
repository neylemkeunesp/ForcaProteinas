# Plano de trabalho — Forças de Casimir entre proteínas (inclusões) em membrana fluida

*Base: `READMe.md` e `gemini-code-1797109774284.sh` em `~/Projetos/ForcaProteinas`. Versão 0, 12/12/2026.*

## 0. Onde estamos

O README propõe dois motores: (i) **exato gaussiano** — $F(R,L)=\tfrac12 k_BT\ln\det' (P^TMP)$ com $M=\kappa A_c\,\Delta_d^T\Delta_d$ em rede triangular com PBC; (ii) **Monte Carlo** (TI/BAR) para validar e para o regime não linear. O script `.sh` gera um protótipo do motor exato.

**Rodei o protótipo** (scipy/SuperLU, sem CHOLMOD):

- Testes passam (simetria, modo zero, invariância de $V$ em $\kappa$). $L=48$ leva ~1 s.
- O ajuste ingênuo $V=-\mathcal C k_BT\,a^4 S_4+c$ dá $\mathcal C\approx 2{,}7$ e é **estável em $L$** ($L=96$: 2,68; $L=128$: 2,67) — logo não é efeito de tamanho finito.
- Mas $\mathcal C$ **cresce com o raio** do disco: $r/a_0=2,3,4 \Rightarrow \mathcal C_{\rm ingênuo}=2{,}67;\,3{,}27;\,4{,}04$.
- Escrevendo $-k = \mathcal C\,a_{\rm ef}^4$ com $a_{\rm ef}=r-\delta$: $(-k)^{1/4}$ vs $r$ tem inclinação 1,48–1,64, i.e. $\mathcal C^{1/4}\approx1{,}56\Rightarrow\mathcal C\approx 6$, com $\delta\approx0{,}4\,a_0$.

Interpretação provisória: o código reproduz o valor contínuo $\mathcal C=6$ (discos rígidos livres para transladar e inclinar, membrana sem tensão) **desde que se use um raio efetivo**. A degenerescência $\mathcal C \leftrightarrow a_{\rm ef}$ é *o* problema central de calibração — mais do que o fator do Laplaciano, que já está correto ($2/3a_0^2$).

### Atualização 12/12/2026 — F0, F1, F2 concluídas
- Pacote `membrane_casimir/` (pacote `casimir`), 22 testes verdes.
- **Novo motor exato por função de Green (FFT)**: F = ½ ln det(QᵀGQ). Idêntico ao log-det esparso (testado) e ~1000× mais rápido; L = 2048, r até 16 a₀ em ~2 min. Substitui CHOLMOD como motor de produção.
- F1: dispersão, equipartição (127,51 ± 0,06 vs 127,5) e espectro por MC local conferem; τ ∝ L^3,6.
- F2: **C = 6,0 ± 0,1** (0° e 30°), com a_ef = a_area − 0,75 a₀. O valor contínuo é recuperado; a interpretação provisória acima está confirmada, com δ medido em relação ao raio de área.
- F3 (12/12): colapso FSS com imagens 2D ok; estimador local dá C = 6,06 e k₆/(k₄a_ef²) ≈ 3,3. bc inclinação fixa/preso: longo alcance tipo log, dependente de L (teoria a conferir).
- F4 (13/12): HMC com massa de Fourier, sem viés, ganho de ~750× em τ; TI/BAR compatíveis com o exato (≤ 1,9σ), mas a variância extensiva (σ ≈ 200× o sinal) impede medir C por MC direto.
- F6a (13/12): um laço exato via Wick implementado e validado (reproduz Peliti–Leibler). A correção O(ε) tem cauda R⁻² ∝ a⁴ (tipo tensão), que não some com o contratermo de tensão da autoenergia. Em aberto: prescrição de tensão nula e limite contínuo r/a₀ → ∞.
- F6b (13/12): r até 12. Resíduo Â ∝ (a₀/a)^0,46, monotonicamente decrescente; um R⁻² universal (A ∝ a²) está excluído, mas não dá para afirmar que o resíduo some (interceptos 0,05–0,07). Hipótese: contratermos localizados na borda dos discos (tensão de linha gerada no UV).
- F6c (13/12): confirmada. Tensão de bulk + tensão de linha de inclinação, com constantes universais, explicam a cauda R⁻² com 2 % rms em 8 raios. Pendências: σ_t ajustado é cerca de 2× o da autoenergia; c₁ exige fixar σ e γ por condições de renormalização independentes.
- F6d (13/12): σ = ρ da autoenergia fica confirmado sem ajuste. A cauda R⁻² restante está inteiramente localizada na borda dos discos, ou seja, a interação renormalizada não tem R⁻². c₁ depende do esquema: é preciso uma condição física para o módulo de inclinação/tensão de linha da inclusão.
- F7 (13/12): γ fixado pelo disco isolado (módulo de inclinação renormalizado nulo), sem ajuste: concorda com o ajuste no par a 2–14% e remove 95–99% da cauda R⁻². c₁ continua indeterminado por causa da deriva IR de γ (campo ~ r ln r). Próximo: definição de γ imune ao IR (disco numa coroa com borda externa fixa).
- F8 (13/12): coroa engastada (independente de L). γ(ρ_out) corre sem patamar e colapsa com o caso periódico (ρ_out≈L/2); o γ do par corresponde à escala IR ~ caixa. c₁ só existe como c₁(μ). Próximo natural: tensão σ pequena como regulador físico, V(R;ξ) para a≪R≪ξ e fluxo de γ.
- F9 (13/12): σ = 1/ξ² no motor a um laço. γ do disco isolado ainda corre com ξ, mas o γ que zera a cauda no par é ~independente de ξ (local). Com a cauda removida, c₁ = −0,1 ± 1,2 (r=3–8, ξ=16–64), compatível com zero: |c₁|ε ≲ 2ε.
- F10 (13/12): campo médio contínuo (co-inclinação até ξ, K_G≈4πκ/Λ) confirmado a 1–3%. Decomposição exata γ_disco = P1+P2+P3; a corrida está em P3 (modo mole), ∝ 1/Λ, com P3∞≈2,5 universal. γ_disco(∞) − γ_par ≈ 0,6 ≈ P3∞/4 em r = 4 e 6 (fator ¾ empírico, a derivar).
- F11 (13/12): P3∞ universal (r=3–8); offset ≈ P3∞/4 em r=3,4,6. Argumento combinatório dá 1; decomposição exata no par mostra cancelamentos grandes (regiões co-inclinadas sobrepostas). ¾ segue efetivo; derivação exige problema contínuo de dois centros.
- F12 (13/12, Ney escolheu MC além de um laço): Helfrich completo + HMC com vínculos exatos. Tensão induzida −0,906 kT/a0² (contratermo; σ_ct ≈ 0,906 − 0,76ε para σ_R=0). κ_R/κ ≈ 1,00/0,99/0,96 (ε=0,1/0,2/0,3). TI direta inviável (σ_ΔH ≈ 3,3 kT, ~60 h por nó). Rotas: ε² exato por Wick (rede pequena) ou observáveis locais.
- F13 (13/12, Ney escolheu ε² por Wick): motor de 2ª ordem exato (twoloop.py) validado contra amostragem. Par L=48 r=2: c₁ = −0,39 (ok); 2ª ordem dominada pelo setor de inclinação (γ₁²), muda de sinal; c₂ não extraível. Próximo, se seguir: motor de 2ª ordem em larga escala (FFT + posto baixo) com σ como regulador.

## 1. Objetivos

1. **O1 (validação):** reproduzir numericamente $V(R)\simeq-6\,k_BT\,a^4/R^4$ para dois discos rígidos livres, com barra de erro em $\mathcal C$ ≲ 2 %, e o caso preso ($h=0$), cuja dependência em $R$ é qualitativamente diferente (log).
2. **O2 (ferramenta):** código Python modular, testado, reutilizável (motor exato + MC).
3. **O3 (física nova) — a definir:** ver §6. É aqui que o MC passa a ser necessário.

## 2. Modelo físico

- Helfrich, Monge gauge, quadrático: $\mathcal H=\tfrac\kappa2\int(\nabla^2h)^2 + \tfrac\sigma2\int(\nabla h)^2$. Começar com $\sigma=0$; incluir $\sigma$ como parâmetro desde já (só soma $\sigma A_c\,G$ a $M$, com $G$ o Laplaciano de grafo).
- Rede triangular $L\times L$, PBC, $a_0=1$. Inclusões: discos rígidos de raio $r$, graus de liberdade $(h_\alpha,n_{\alpha x},n_{\alpha y})$ via $h=Pq$; modo zero removido fixando $h_1=0$.
- Variantes de condição de contorno: (a) livre (altura+inclinação), (b) inclinação fixa, (c) presa. Cada uma tem assintótica própria — servem de testes cruzados.
- Observação: o Jacobiano de $P$ só é independente de $R$ se as duas máscaras forem idênticas para todo $R$ → amostrar $R$ apenas em vetores da rede (como o README já recomenda).

## 3. Etapas de implementação

| Fase | Conteúdo | Critério de saída |
|---|---|---|
| **F0** Ambiente | venv, `scikit-sparse` (SuiteSparse via Homebrew/conda no Mac M), refatorar o `.sh` em pacote `src/`, git | `pytest` verde; CHOLMOD ativo |
| **F1** Membrana livre | espectro de $\Delta_d$ vs dispersão analítica da rede triangular; MC de equipartição $\langle\mathcal H\rangle=\frac{N-1}2k_BT$; espectro $\langle|h_q|^2\rangle=k_BT/(A\kappa q^4)$ | erro relativo < 1e-3 nos modos de $q$ pequeno |
| **F2** Inclusão única e raio efetivo | $F_1(r)$ para $r/a_0\in\{2,\dots,8\}$; duas definições de contorno (perímetro vs disco cheio); definir $a_{\rm ef}$ **independentemente** do potencial de par (p.ex. pela resposta a um torque/inclinação de uma inclusão isolada, ou por área) | $a_{\rm ef}(r)$ tabelado; isotropia testada nas direções 0° e 30° |
| **F3** Potencial de par (exato) | $V(R,L)$ para $L\le 256$ (CHOLMOD aguenta $N\sim10^5$); ajuste $V=-\mathcal C a_{\rm ef}^4 S_4 - c_6 a_{\rm ef}^6 S_6 + c$; extrapolar $r/a_0\to\infty$ | $\mathcal C=6\pm0{,}1$; resíduos sem estrutura |
| **F4** Monte Carlo | Metropolis local + movimentos em Fourier (ou Hybrid MC) com Numba; TI em $\lambda$ (acoplamento das restrições) e BAR $R\to R+a_0$ | concorda com F3 dentro de 2σ em 3–4 valores de $R$ |
| **F5** FSS e imagens | $L\in\{24,\dots,256\}$, colapso $L^4[V(R,L)-V(L/2,L)]$ vs $R/L$; soma de imagens 2D (já no protótipo) | colapso visual + $\chi^2$ |
| **F6** Helfrich não linear | ver §7 | $\mathcal C(k_BT/\kappa)$ com $\mathcal C(0)=6$ recuperado |

## 4. Validação (resumo)

- **Analítica:** dispersão discreta, equipartição, $\mathcal C=6$ (livre, $\sigma=0$), caso preso, limite com tensão ($V\propto R^{-4}$ só para $R\ll\sqrt{\kappa/\sigma}$; decaimento diferente acima).
- **Internas:** invariância em $\kappa$ (já testada); simetria $V(\mathbf R)=V(-\mathbf R)$; isotropia 0°/30°; convergência em $L$ e em $r/a_0$.
- **Cruzada:** motor exato × MC. Também amostragem direta $h = \mathcal L^{-T}z$ (Cholesky) como terceiro estimador barato.
- **Numérica:** float64 obrigatório ($\mathrm{cond}\,M\sim L^4$); verificar que `splu` e CHOLMOD dão o mesmo log-det.

## 5. Entregáveis

1. Pacote `membrane_casimir/` (git, testes, `params.yaml`), CHOLMOD + MC Numba.
2. Notebook de validação F1–F3 com figuras (matplotlib, prontas para LaTeX).
3. Tabela $\mathcal C(r/a_0, L)$ e extrapolação; figura de colapso FSS.
4. Nota técnica em LaTeX (método, calibração do raio efetivo, comparação exato × MC).
5. (F6) resultados da extensão escolhida.

## 6. Decisão (12/12/2026)

Física nova escolhida: **(A) Helfrich não linear**. O MC passa a ser o motor principal; o motor exato vira referência e ponto de partida.

## 7. Fase F6 — Helfrich não linear

**Modelo.** Monge gauge completo: $\mathcal H=\int d^2x\,\sqrt g\,[\tfrac\kappa2(2H)^2+\sigma]$, com $g=1+|\nabla h|^2$ e $2H=\nabla\cdot(\nabla h/\sqrt g)$. Parâmetro de controle: $\epsilon=k_BT/\kappa$ (correções não lineares $\propto\epsilon$). Expectativa: $\mathcal C(\epsilon)=6+c_1\epsilon+O(\epsilon^2)$.

**Pontos delicados.**
- **Medida:** no Monge gauge não linear a medida invariante tem fator local $\prod_i g_i^{\alpha}$ (discussão Cai–Lubensky–Nelson–Powers, J. Phys. II 1994); o valor de $\alpha$ muda $c_1$. Implementar $\alpha$ como parâmetro e rodar ao menos dois valores.
- **Discretização da curvatura:** diferenças finitas na rede triangular (consistente com F1–F5) ou cotangente/discreto em malha triangulada; testar convergência em $a_0$.
- **Validade do Monge gauge:** monitorar $\langle|\nabla h|^2\rangle$; se $\epsilon$ grande (overhangs), migrar para superfície triangulada dinâmica (Gompper–Kroll) — fora do escopo inicial.

**Estratégia de energia livre (o ponto-chave).** Usar o gaussiano como referência:
$$F_{\rm NL}(R)=F_G(R)+\int_0^1 d\lambda\,\langle\mathcal H_{\rm NL}-\mathcal H_G\rangle_\lambda,\qquad \mathcal H_\lambda=\mathcal H_G+\lambda(\mathcal H_{\rm NL}-\mathcal H_G).$$
$F_G(R)$ vem exato do motor F3; o MC só calcula a correção, cuja variância é pequena para $\epsilon$ pequeno. Diferenças em $R$ via BAR entre $R$ e $R+a_0$ como checagem. O sinal $\mathcal C$ é $O(R^{-4})$ — sem essa subtração o ruído $O(L^2)$ mata o sinal.

**Amostragem.** HMC com matriz de massa $M_G^{-1}$ (pré-condicionamento de Fourier generalizado, usando a fatoração de Cholesky já disponível): elimina o critical slowing down $\tau\propto L^4$. Implementação em Numba ou JAX (gradiente automático de $\mathcal H_{\rm NL}$). Inclusões: mesmos 5 graus rígidos de F3, agora com $\sqrt g$ consistente dentro do disco.

**Validação de F6.** (i) $\lambda=0$ reproduz F3 exatamente; (ii) $\epsilon\to0$ dá $\mathcal C\to6$; (iii) expansão perturbativa a um laço de $\langle\mathcal H_{\rm NL}-\mathcal H_G\rangle_G$ calculada com o motor exato (contrações de Wick usando $M^{-1}$) confere com o MC para $\epsilon$ pequeno — isso dá $c_1$ semi-analítico.

**Entregável extra:** $\mathcal C(\epsilon,\alpha)$ e $c_1$ comparados com teoria de perturbação.

Referências para O1: Goulian, Bruinsma & Pincus, EPL 22, 145 (1993); Park & Lubensky, J. Phys. I 6, 1217 (1996); Lin, Zandi, Mohideen & Pryadko, PRL 107, 228104 (2011) / arXiv:1009.0724 (tensão). *Conferir o coeficiente 6 e a definição de $a$ nessas fontes antes de fixar o critério de F3.*
