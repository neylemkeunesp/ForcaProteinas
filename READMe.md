A arquitetura mais eficaz para este projeto combina um motor exato baseado em álgebra linear esparsa (log-determinante do Hessiano) com um motor estocástico de Monte Carlo (TI/BAR), permitindo eliminar o ruído estatístico $O(L^2)$ no regime gaussiano e estabelecer uma referência exata para extensões não lineares.
Antes de estruturar o código, vale destacar uma propriedade matemática central do modelo formulado: como o Hamiltoniano de Helfrich no Monge gauge é estritamente quadrático em $\{h_i\}$ e as restrições nas inclusões são lineares, a função de partição $Z(R, L)$ é uma integral gaussiana multivariada. Em vez de depender exclusivamente de amostragem estocástica — cuja variância cresce com o número de sítios $N \propto L^2$ e facilmente mascara um sinal $O(R^{-4})$ —, podemos calcular $F(R, L)$ com precisão de máquina diretamente a partir do espectro da matriz de rigidez esparsa.
1. Fundamento Matemático e Dois Pontos Críticos de Calibração
No regime quadrático, escrevemos o Hamiltoniano discreto na forma matricial $\mathcal{H}_d = \frac{1}{2} \mathbf{h}^T \mathbf{M} \mathbf{h}$, em que $\mathbf{M} = \kappa A_{\text{célula}} \mathbf{L}^T \mathbf{L}$ é o operador bi-harmônico discreto ($\mathbf{L}$ representa $\Delta_d$). Integrando sobre os graus de liberdade livres da membrana, a energia livre resulta diretamente de:
$$F(R, L) = \frac{1}{2} k_B T \ln \det{}' \mathbf{M}_{\text{eff}}(R, L) + \text{const.}$$
em que o apóstrofo indica a exclusão do modo zero translacional ($q = 0$). Antes de iniciar as simulações, dois detalhes conceituais merecem verificação explícita no código:
Fator de normalização do Laplaciano discreto: Na rede triangular regular com constante $a_0$ e $N_i = 6$ vizinhos, a expansão de Taylor fornece $\sum_{j=1}^6 (h_j - h_i) = \frac{3}{2} a_0^2 \nabla^2 h_i + O(a_0^4)$. Assim, o operador consistente com o limite contínuo é $\Delta_d h_i = \frac{2}{3 a_0^2} \sum_{j} (h_j - h_i)$ (ou $\frac{4}{N_i a_0^2}$). A expressão $\frac{4}{3 N_i}$ difere por um fator $3$ e pela escala $a_0^{-2}$; calibrar esse fator logo no primeiro benchmark garante que a energia de flexão e a equipartição correspondam exatamente ao contínuo.
Inclusões presas (pinned) vs. inclusões rígidas livres: Se os discos podem flutuar livremente em altura $h_\alpha$ e inclinação $\mathbf{n}_\alpha$ mantendo-se planos, devemos projetar os sítios de cada inclusão em seus 3 modos rígidos $(h_\alpha, n_{\alpha,x}, n_{\alpha,y})$ via complemento de Schur. Essa distinção é essencial: inclusões totalmente fixas alteram o expoente assintótico e a constante $\mathcal{C}$ em relação ao caso físico de proteínas móveis na bicamada.
2. Arquitetura do Projeto Computacional
Recomendo uma estrutura modular em Python, combinando scipy.sparse (ou scikit-sparse/CHOLMOD) para o motor exato e Numba (ou C++/pybind11) para o motor de Monte Carlo:
membrane_casimir/
├── config/
│   └── params.yaml             # L, a0, a, kappa, kBT, lista de distâncias R
├── src/
│   ├── lattice.py              # Rede triangular, PBC, matriz de adjacência e máscaras circulares
│   ├── operators.py            # Construção esparsa de Delta_d e da matriz bi-harmônica M
│   ├── constraints.py          # Projeção de modos rígidos (free vs. pinned) e complemento de Schur
│   ├── solvers/
│   │   ├── exact_gaussian.py   # Cálculo exato de F(R,L) via Cholesky esparso / log-det
│   │   └── mc_engine.py        # Monte Carlo acelerado (Numba) + TI / Umbrella / BAR
│   └── analysis/
│       ├── benchmarks.py       # Espectro analítico (FFT/Brillouin) e teste de equipartição
│       └── fss.py              # Colapso L^4 V(R,L) e ajuste com soma de imagens 2D
├── notebooks/
│   └── 01_validacao_e_fss.ipynb
└── tests/
    └── test_operators.py       # Testes unitários de simetria, modo zero e conservação

3. Roteiro de Execução em 4 Fases
Fase 1: Benchmark Analítico (Membrana Livre)
Objetivo: Validar a geometria da rede triangular, as PBCs e o operador $\Delta_d$.
Procedimento: Diagonalizar (ou aplicar FFT em rede hexagonal) o operador $\Delta_d$ sem inclusões e comparar os autovalores numéricos com a relação de dispersão analítica da rede triangular.
Critério de aprovação: Os autovalores para pequenos vetores de onda devem seguir $\lambda(\mathbf{q}) \approx -q^2$, e uma rodada curta de Monte Carlo deve reproduzir exatamente a equipartição $\langle \mathcal{H}_d \rangle = \frac{N - 1}{2} k_B T$.
Fase 2: Inclusão Única e Artefatos de Discretização (UV)
Objetivo: Isolar efeitos de malha (staircasing do contorno circular) e medir a energia de auto-solvatação $F_1(L)$.
Procedimento: Variar a resolução da inclusão mantendo $a/L$ fixo — por exemplo, $a/a_0 \in \{2, 3, 4, 6\}$ — e comparar dois esquemas de contorno: restrição apenas no perímetro versus restrição em todo o disco interno.
Benefício prático: Permite escolher o menor $a/a_0$ que já preserva a isotropia rotacional do potencial antes de escalar para redes grandes.
Fase 3: Potencial de Par $V(R, L)$ — Motor Exato e Validação Estocástica
Motor Exato (Produção Gaussiana): Para cada par $(R, L)$, montar a matriz reduzida $\mathbf{M}_{\text{eff}}$ (usando ordenação Nested Dissection / AMD para minimizar o fill-in da fatoração de Cholesky) e calcular $V(R, L) = F(R, L) - F(R_{\text{ref}}, L)$, com $R_{\text{ref}} = L/2$ ou extrapolação em $L$. Para $L$ até ~120 ($N \approx 1,4 \times 10^4$), cada ponto leva frações de segundo e tem ruído estatístico zero.
Motor Monte Carlo (Validação e Extensões): Implementar movimentos locais combinados com movimentos no espaço de Fourier (para eliminar o critical slowing down $\tau \propto L^4$ da dinâmica bi-harmônica). Usar Integração Termodinâmica (TI) variando um parâmetro de acoplamento harmônico $\lambda \in [0, 1]$ que liga a rigidez das restrições, ou BAR entre configurações adjacentes $R \to R + a_0$. O resultado deve coincidir com o motor exato dentro das barras de erro.
Fase 4: Finite-Size Scaling (FSS) e Soma de Imagens 2D
Varredura sistemática: Executar para $L \in \{24, 36, 48, 64, 96, 128\}$ ao longo de dois eixos da rede (direção principal $0^\circ$ e diagonal $30^\circ$) para verificar isotropia.
Colapso de dados: Plotar $f(R/L) = L^4 [V(R, L) - V(L/2, L)]$ em função de $u = R/L$.
Correção de imagens periódicas: Em vez de restringir o ajuste à aproximação 1D $R^{-4} + (L-R)^{-4}$, utilize a soma truncada sobre a rede recíproca/real de imagens 2D:

$$S_4(\mathbf{R}, L) = \sum_{\mathbf{n} \in \mathbb{Z}^2, \, \vert{}\mathbf{n}\vert{} \le n_{\max}} \frac{1}{\vert{}\mathbf{R} + \mathbf{n}L\vert{}^4}$$

(com $n_{\max} \approx 5$ a soma já converge rapidamente por decair como $n^{-4}$). Ajustar $V(R, L) = -\mathcal{C} k_B T a^4 S_4(\mathbf{R}, L) + C(L)$ isola a constante universal $\mathcal{C}$ sem viés das imagens laterais.
4. Armadilhas Numéricas e Limitações a Monitorar
Número de condição da matriz bi-harmônica: Como $\mathbf{M} \propto \Delta_d^2$, o número de condição cresce como $O(L^4)$. Para $L$ grande (acima de ~150), o uso de precisão dupla (float64) é obrigatório, e a remoção exata do modo zero (fixando $h_0 = 0$ ou adicionando um projetor $\epsilon \mathbf{1}\mathbf{1}^T$ e subtraindo $\ln(N\epsilon)$ no final) evita instabilidades numéricas na fatoração de Cholesky.
Discretização da distância $R$: Na rede triangular, nem toda distância contínua $R$ coincide com vetores da rede. Recomenda-se amostrar $R$ nos múltiplos exatos dos vetores primitivos $\mathbf{e}_1$ e $\mathbf{e}_1 + \mathbf{e}_2$ para manter a simetria exata das máscaras das duas inclusões.
Limites do motor exato: A fatoração de Cholesky vale estritamente enquanto o Hamiltoniano for quadrático e as restrições lineares. Se o projeto avançar para curvatura espontânea não linear, área projetada grande ($\vert{}\nabla h\vert{} \sim 1$) ou interações estéricas entre proteínas móveis, o motor estocástico (MC + TI/BAR) assume o protagonismo, já validado no limite linear.Decisões de Arquitetura do Protótipo
Inclusões rígidas livres via projeção ($P^T M P$): Em vez de prender as inclusões em $h = 0$ (o que altera o expoente físico), cada disco rígido é parametrizado por seus 3 modos rígidos $(h_\alpha, n_{\alpha,x}, n_{\alpha,y})$. A matriz esparsa $P$ mapeia os graus de liberdade reduzidos para o campo completo $\mathbf{h} = P\mathbf{q}$, garantindo o cálculo exato do determinante efetivo.
Remoção exata do modo zero: Fixar apenas a altura da primeira inclusão ($h_1 = 0$) elimina o modo translacional global ($q = 0$) sem introduzir ruído numérico nem alterar a física relativa (a inclusão 2 continua livre para flutuar em altura e ambas inclinam livremente).
Fatoração esparsa com fallback: O código utiliza sksparse.cholmod (Cholesky esparso) se disponível no ambiente, com fallback automático para scipy.sparse.linalg.splu (que calcula $\ln \det M = \sum \ln \vert{}U_{ii}\vert{}$ com precisão de máquina para matrizes simétricas positivas definidas).
Código Completo (casimir_exact.py)
