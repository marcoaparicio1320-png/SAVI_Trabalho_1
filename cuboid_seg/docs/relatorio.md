# Relatório — Segmentação de cuboides por Lloyd generalizado

*Versão 0.2 · implementação em Rust (biblioteca principal) com API Python e uma implementação de referência em Python puro*

Este relatório explica o algoritmo do projeto `cuboid_seg`, que divide uma nuvem de
pontos 3D em caixas retangulares (cuboides) e estima a posição, a orientação e as
dimensões de cada uma. O foco aqui é o porquê e a matemática; o documento companheiro,
o [Guia do código](guia_do_codigo.md), descreve função a função como isto está
implementado, em Rust e em Python.

---

## 1. Problema e objetivos

**Entrada.** Uma nuvem de N pontos pᵢ ∈ ℝ³, guardada como uma matriz N × 3. Representa as
superfícies visíveis de uma ou várias caixas, pode juntar várias vistas de um sensor e tem
ruído e alguns pontos espúrios (outliers). O chão e o fundo já foram removidos: cada
chamada recebe um único aglomerado (cluster) de caixas. Não há normais nem cores.

**Saída.**

- Para cada caixa k: o centro tₖ, a rotação Rₖ e as meias-dimensões hₖ (secção 3).
- Para cada ponto: a caixa a que pertence e a face dessa caixa que o explica, ou a
  etiqueta −1 (outlier).
- O número de caixas K, que não é conhecido à partida.

**Porque é difícil.**

- **Caixas encostadas:** duas caixas em contacto formam uma superfície contínua; nenhum
  critério de distância simples as separa, como faria um clustering espacial.
- **Orientações arbitrárias:** não se pode assumir que as caixas estão alinhadas com os
  eixos.
- **Superfície, não volume:** só se observam pontos nas faces; o interior é vazio e as faces
  de contacto ou apoiadas no chão não têm pontos.
- **Modelo de tamanho desconhecido:** é preciso decidir quantas caixas existem, sem inventar
  caixas que não existem nem fundir caixas distintas.

**Ideia central.** Generalizar o algoritmo de Lloyd (o k-means clássico): em vez de cada
grupo ser representado por um centroide, cada grupo é representado por um cuboide, e cada
ponto é explicado pela face finita mais próxima de algum cuboide. O algoritmo alterna entre
atribuir pontos a faces e reajustar os cuboides, e decide o número de caixas minimizando um
único custo com uma penalização por caixa.

---

## 2. Visão geral

O algoritmo tem duas metades: primeiro propõe caixas a partir da geometria local (etapas 1
a 3), depois afina-as e decide quantas são, minimizando um único custo J (etapas 4 e 5).

```mermaid
flowchart LR
    P["nuvem N×3"] --> E1["1. Escalas e normais<br/>espaçamento s, ruído σ, PCA"]
    E1 --> E2["2. Patches planares<br/>region growing"]
    E2 --> E3["3. Caixas iniciais<br/>candidatos + seleção"]
    E3 --> E4
    subgraph E4 ["4. Lloyd generalizado"]
        A["atribuir pontos<br/>a faces"] --> R["reajustar<br/>cada caixa"]
        R --> A
    end
    E4 --> E5["5. N.º de caixas<br/>adicionar / fundir / remover"]
    E5 -- "J desce: novo Lloyd" --> E4
    E5 --> OUT["caixas + etiquetas"]
```

Há dois ciclos. Dentro do Lloyd, atribuir e reajustar alternam até estabilizar. Fora dele,
cada alteração ao número de caixas que baixe J volta a correr o Lloyd. As secções 3 a 10
descrevem cada caixa do diagrama; a secção 11 descreve as duas implementações.

Uma execução real, com o exemplo do projeto (três caixas encostadas, cerca de 31 000
pontos):

![Entrada, verdade, patches, caixas iniciais e resultado final no exemplo das três caixas](img/exemplo_pipeline.png)

Da esquerda para a direita: a nuvem de entrada; a verdade (cor = caixa real); os 14 patches
planares; as 4 caixas iniciais, uma delas uma caixa "de ar" no canto entre duas caixas; e o
resultado final, onde a fase de remoção eliminou essa caixa e ficaram as 3 corretas. A
versão Rust e a versão Python dão exatamente este resultado (J = 83 473 nas duas).

---

## 3. O cuboide e a distância a uma face finita

Um cuboide é descrito por três objetos: o centro t ∈ ℝ³, uma rotação própria R ∈ SO(3)
(RᵀR = I, det R = +1) e as meias-dimensões h = (hₓ, hᵧ, h_z), todas positivas. As colunas de R
são os eixos da caixa escritos em coordenadas do mundo. Um ponto passa de coordenadas do
mundo para coordenadas locais da caixa, e vice-versa, por:

$$
q = R^\top (p - t), \qquad p = R\,q + t
$$

Nas coordenadas locais a caixa é simplesmente |qₗ| ≤ hₗ para l = x, y, z. Tem seis faces,
numeradas pelo eixo j e pelo sinal s ∈ {+1, −1}; a face (j, s) é o retângulo qⱼ = s·hⱼ, |qₗ| ≤ hₗ
(l ≠ j), e a sua normal exterior no mundo é s·R[:, j].

**Porque não basta a distância ao plano.** O plano de uma face é infinito. Usar a
distância ao plano faria um ponto do topo de uma caixa vizinha, à mesma altura, parecer
pertencer à face errada. É exatamente o caso de duas caixas encostadas com o mesmo topo.
Por isso usa-se a distância ao retângulo finito.

**Dedução.** O ponto da face mais próximo de q obtém-se fixando a coordenada normal
(qⱼ = s·hⱼ) e projetando as outras duas no intervalo [−hₗ, hₗ], porque a face é o produto de
dois intervalos independentes. A distância ao quadrado é então exatamente:

$$
d^2_{j,s}(q) = (q_j - s\,h_j)^2 + \sum_{l \neq j} \max\big(0,\; |q_l| - h_l\big)^2
$$

O primeiro termo é a distância ao plano; o segundo mede quanto o ponto passa além das
arestas do retângulo e é zero se a projeção cair dentro da face. Duas propriedades úteis,
verificadas nos testes (nas duas implementações):

- o mínimo sobre as seis faces é a distância à superfície da caixa, igual ao valor absoluto
  da distância com sinal ao sólido;
- coincide com a distância, calculada por força bruta, a uma grelha densa de pontos da face.

A distância com sinal ao sólido (negativa dentro) também é usada, para detetar pontos
dentro de caixas e caixas sobrepostas. Com d = |q| − h, componente a componente:

$$
\mathrm{sd}(q) = \big\lVert \max(d, 0) \big\rVert + \min\big(\max_l d_l,\; 0\big)
$$

**Simetria.** A mesma caixa admite 24 descrições (R, h): trocar a ordem dos eixos ou o
sentido de dois deles, permutando h em conformidade. Isto não atrapalha o algoritmo, mas
importa quando se comparam duas caixas (por exemplo, para decidir se são paralelas).

---

## 4. Pré-processamento: escalas, normais e curvatura

**Escalas relativas.** Todas as tolerâncias do algoritmo são expressas em função de duas
escalas medidas nos próprios dados, por isso as unidades (m, mm) são indiferentes:

- **espaçamento s:** a mediana da distância de cada ponto ao seu vizinho mais próximo
  (estimada sobre 5000 pontos sorteados);
- **ruído σ:** o desvio-padrão típico da distância dos pontos ao plano local (abaixo).

**PCA de uma vizinhança.** Para cada ponto tomam-se os k = 20 vizinhos mais próximos
x₁, …, xₖ, com média m, e calcula-se a matriz de covariância:

$$
C = \frac{1}{k} \sum_{i=1}^{k} (x_i - m)(x_i - m)^\top, \qquad \lambda_0 \le \lambda_1 \le \lambda_2
$$

Os vetores próprios de C são as direções principais da vizinhança. Numa superfície plana, os
pontos espalham-se ao longo de duas direções e quase nada na terceira. Daqui saem três
grandezas:

- **normal:** o vetor próprio de λ₀, a direção de menor dispersão;
- **curvatura** (*surface variation*): c = λ₀ / (λ₀ + λ₁ + λ₂); vale 0 num plano perfeito e
  aumenta nas arestas e cantos, até 1/3 para pontos espalhados por igual;
- **ruído local:** √λ₀, a dispersão fora do plano.

**Estimativa do ruído.** σ é a mediana de √λ₀ na metade mais plana das vizinhanças, para que
arestas e cantos não a inflacionem. Como o plano ajustado a k pontos absorve 3 graus de
liberdade, multiplica-se por √(k/(k−3)). Para dados sem ruído impõe-se σ ≥ 0,25·s.

**O sinal das normais.** A PCA não distingue n de −n, e sem a posição de uma única câmara (os
dados juntam várias vistas) não há forma direta de as orientar. O algoritmo foi desenhado
para nunca precisar disso: os custos usam |n · n_f| e, onde é preciso um sentido (o exterior
de uma caixa), ele é deduzido da geometria (secção 6).

**Pontos de superfície.** Um ponto conta como "de superfície" se o seu 6.º vizinho estiver a
menos de 3·s. Os outliers isolados falham este teste e, por isso, não servem de prova contra
uma caixa (secção 6).

---

## 5. Patches planares por region growing

Um patch é um pedaço de superfície aproximadamente plano, candidato a face (ou parte de
face) de uma caixa. Os patches servem apenas para propor caixas; não decidem a que caixa
pertence cada ponto.

**Algoritmo.** Os pontos são visitados por ordem crescente de curvatura, porque os mais
planos são as melhores sementes. A partir de cada semente ainda livre, uma região cresce em
largura (BFS) sobre o grafo dos k vizinhos mais próximos. Um vizinho p entra na região, de
plano (n_R, c_R), se cumprir os dois testes:

$$
|n_p \cdot n_R| \ge \cos 12^\circ \qquad \text{e} \qquad |(p - c_R) \cdot n_R| \le \max(3\sigma,\; s/2)
$$

- **Valor absoluto no primeiro teste:** torna-o indiferente ao sinal arbitrário das normais.
- **Plano atualizado:** o plano da região é reajustado por PCA sempre que a região cresce
  cerca de 1,6 vezes, para acompanhar a superfície sem ficar preso à normal da semente.
- **Arestas e cantos:** os pontos com curvatura acima do percentil 85 podem entrar numa
  região, mas não a propagam. Como as arestas têm curvatura alta, as regiões param nelas.
- **Regiões pequenas:** com menos de 40 pontos são descartadas, e os seus pontos ficam livres
  para outras regiões.

**O que pode correr mal.** Duas caixas encostadas com faces exatamente coplanares (por
exemplo, o mesmo topo) dão um único patch que atravessa as duas caixas. A inicialização tem
de lidar com isso (secção 6). Uma face muito ruidosa pode, pelo contrário, partir-se em vários
patches, o que é inofensivo.

---

## 6. Inicialização: candidatos a caixa e seleção de modelo

Tal como no k-means, o resultado do Lloyd depende muito do ponto de partida. A
inicialização gera muitas hipóteses de caixa ao mesmo tempo e escolhe o subconjunto que
melhor explica os dados.

### 6.1 Candidatos a partir de pares e triplos de patches

Dois patches a e b podem ser duas faces da mesma caixa se cumprirem três condições:

1. **Proximidade:** estão a menos de 6·s + 3σ um do outro, ou a menos de metade do diâmetro
   do maior patch, porque a aresta comum pode estar tapada por outra caixa.
2. **Perpendicularidade:** |n_a · n_b| < sin 12°.
3. **Canto convexo:** cada patch está atrás do plano do outro.

A condição 3 é usada para escolher os sinais das normais, o que resolve a ambiguidade da
PCA. Inverte-se n_a se a mediana de n_a · (p − c_a), sobre os pontos p do patch b, for
positiva, e o mesmo para n_b. As normais ficam assim a apontar para fora da caixa
hipotética. Três patches mutuamente compatíveis (um canto de caixa) dão um candidato mais
forte.

**Orientação.** R é a rotação mais próxima, em norma de Frobenius, da matriz [n_a, n_b, n_c]
(com n_c = n_a × n_b para um par). É o problema de Procrustes ortogonal, resolvido por SVD:

$$
M = U S V^\top \;\Rightarrow\; R = U\,\mathrm{diag}\big(1, 1, \det(U V^\top)\big)\,V^\top
$$

**Extensões.** Ao longo de cada eixo da caixa:

- os patches cujo plano contém esse eixo dão um intervalo, entre os percentis 0,5 e 99,5
  das coordenadas dos seus pontos;
- um patch cuja normal é esse eixo fixa um dos lados na posição do seu plano.

Geram-se duas variantes, e a seleção decide qual serve:

- **interseção** dos intervalos: certa quando um patch é partilhado com outra caixa (faces
  coplanares);
- **união** dos intervalos: certa quando uma face está parcialmente tapada.

Um terceiro tipo de candidato, usado só na fase de adição (secção 10), parte de um único
patch e dos pontos por explicar que estão atrás dele. A orientação no plano vem do retângulo
de área mínima que envolve o patch, encontrado com *rotating calipers* sobre o fecho convexo.

### 6.2 Seleção: um problema de localização de instalações

Cada candidato k tem um custo cᵢₖ para cada ponto i (secção 7), limitado ao custo de outlier
c_out. Escolhe-se o subconjunto S de candidatos que minimiza:

$$
J(S) = \sum_{i=1}^{N} \min\Big(c_{out},\; \min_{k \in S} c_{ik}\Big) + \beta\,|S|
$$

É o problema clássico de *facility location*: cada caixa é uma instalação com custo fixo β, e
cada ponto é servido pela mais barata. Há duas restrições físicas:

- **sem sobreposição:** duas caixas escolhidas não podem partilhar mais de 20% do volume,
  estimado com uma grelha de 6 × 6 × 6 pontos;
- **sem pontos no interior:** uma caixa opaca não pode ter pontos de superfície dentro dela, a
  mais de 3σ + 2s da superfície. Candidatos com mais de 5% de pontos assim são descartados.

O problema é combinatório, por isso resolve-se de forma aproximada:

- **guloso:** acrescenta-se o candidato com maior ganho Σᵢ max(atualᵢ − cᵢₖ, 0), enquanto o
  ganho exceder β;
- **múltiplos arranques:** repete-se forçando cada um dos 15 melhores candidatos como
  primeira escolha, e fica-se com o melhor J;
- **pesquisa local:** retira-se uma caixa escolhida, proíbe-se e volta-se a preencher; a troca
  fica se J descer.

Os arranques e a pesquisa local corrigem o erro típico do guloso, que é agarrar primeiro uma
caixa grande que cobre duas caixas reais. Todas as caixas saem de hipóteses geradas ao mesmo
tempo; nenhuma é ajustada e removida uma a uma. A secção 12 mostra um caso (uma pilha de
caixas com a mesma base) em que esta correção não chega.

---

## 7. Atribuição de pontos e função objetivo

**Custo de um ponto para uma face.** O ponto pᵢ, com normal nᵢ, explicado pela face f da caixa
k paga:

$$
E_{ikf} = \frac{d^2_f(p_i)}{\sigma^2} + \lambda_n \big(1 - |n_i \cdot n_f|\big), \qquad \lambda_n = 4
$$

O primeiro termo é a distância à face finita (secção 3) em unidades de ruído: um ponto a 2σ
da face paga 4. O segundo penaliza normais incompatíveis com a face: vale 0 se forem
paralelas e 4 se forem perpendiculares. Este termo ajuda a decidir junto às arestas, onde dois
planos estão igualmente perto. O valor absoluto torna-o indiferente ao sinal da normal.

**Atribuição.** Cada ponto vai para o par (caixa, face) mais barato. Se mesmo esse custar mais
do que c_out = 3,5² = 12,25, o ponto é um outlier (etiqueta −1) e paga c_out. Este custo de
outlier impede que pontos espúrios puxem as caixas. A atribuição regista também quantos
pontos tem cada face; uma face com menos de 10 pontos conta como não observada.

**Função objetivo.** O mesmo critério, somado sobre todos os pontos e com uma penalização β
por caixa, é o objetivo de todo o algoritmo:

$$
J = \sum_{i=1}^{N} \min\Big( \min_{k,f} E_{ikf},\; c_{out} \Big) + \beta K
$$

Por omissão β = c_out · 150: uma caixa nova só compensa se tornar cerca de 150 outliers em
pontos bem explicados. A secção 12 mostra que, em nuvens multi-vista densas, β tem de ser
maior.

**Ligação à probabilidade.** Com ruído gaussiano isotrópico, d²/σ² é, a menos de constantes,
−2 vezes o logaritmo da verosimilhança de um ponto. J é portanto uma verosimilhança negativa
robusta, truncada em c_out (equivalente a misturar o modelo com uma distribuição uniforme de
outliers). β funciona como um critério de complexidade, no espírito do AIC/BIC, mas calibrado
em pontos e não em parâmetros.

---

## 8. Ajuste robusto de uma caixa (9 graus de liberdade)

Dada a atribuição, cada caixa é reajustada aos seus pontos, um problema de mínimos quadrados
não-lineares com 9 parâmetros.

**Parametrização.** x = (t, w, u) ∈ ℝ⁹:

$$
R(w) = R_0 \exp\big([w]_\times\big), \qquad h = h_{min} + e^{u}
$$

- **Rotação:** w é um incremento de rotação (vetor de rotação, fórmula de Rodrigues) aplicado
  à rotação atual R₀. R é sempre uma rotação válida, nunca uma matriz 3×3 qualquer. Como a
  otimização parte de w = 0, fica longe das singularidades de qualquer parametrização por
  ângulos.
- **Dimensões:** escrever h através de uma exponencial garante h > h_min > 0 para qualquer
  u, sem restrições explícitas.

**Resíduos por ponto.** Para um ponto da face (j, s), com coordenadas locais q = Rᵀ(p − t) e
eixos no plano da face a e b, todos divididos por σ:

- **plano:** qⱼ − s·hⱼ;
- **limites:** max(0, |q_a| − h_a) e max(0, |q_b| − h_b), o quanto o ponto passa além das arestas;
- **normal:** w_n·(Rᵀn)_a e w_n·(Rᵀn)_b, que se anulam quando a normal é paralela ao eixo j.

Os três primeiros, ao quadrado e somados, são exatamente a distância à face finita d².

**Aperto dos lados não observados.** Se nenhuma face de um lado da caixa tem pontos (o
fundo apoiado no chão, por exemplo), nada impediria esse lado de fugir para longe. Ao longo
do eixo l, os pontos das faces perpendiculares distribuem-se aproximadamente de modo
uniforme em [−hₗ, hₗ], por isso o seu percentil 99,5 deve estar em hₗ(1 − 2·0,005). O resíduo
de aperto, com peso 0,3·√n, puxa o lado para lá.

**Não interpenetração.** Pontos de outras caixas que fiquem dentro desta, com distância com
sinal sd, dão o resíduo max(0, −sd − 2σ)/σ.

**Perda robusta.** Os resíduos por ponto passam por uma perda soft-L1,
ρ(z) = 2(√(1+z) − 1) com escala 1,5σ, que cresce de forma linear e não quadrática para
resíduos grandes. Assim, um ponto mal atribuído tem influência limitada. Os termos de aperto
ficam quadráticos. Na prática, cada resíduo r é substituído por sign(r)·c·√ρ((r/c)²), para que o
otimizador possa minimizar uma soma de quadrados.

**Resolução.** Método de região de confiança *trust-region reflective* (o `trf` do SciPy),
com Jacobiano por diferenças finitas, variáveis escaladas pelas normas das colunas do
Jacobiano e no máximo 60 avaliações por ajuste. A implementação Python chama
`scipy.optimize.least_squares`; a implementação Rust tem um porte do mesmo algoritmo
(subproblema de região de confiança resolvido exatamente por SVD, mesmas regras de
atualização do raio e de paragem), por isso as duas chegam ao mesmo ajuste. Para rapidez,
cada caixa usa no máximo 3000 dos seus pontos, escolhidos de forma uniforme e
determinística, para que os mesmos dados deem sempre o mesmo ajuste.

---

## 9. Iteração de Lloyd generalizada

**O ciclo.** Partindo das caixas iniciais, repete-se:

1. Atribuir cada ponto à face mais barata, ou a outlier (secção 7).
2. Remover as caixas que explicam menos de 150 pontos.
3. Reajustar cada caixa aos seus pontos (secção 8). Os ajustes são independentes, por isso a
   versão Rust fá-los em paralelo.

No k-means, cada passo baixa o custo, e por isso o algoritmo converge. Aqui o passo 3
minimiza um custo robusto ligeiramente diferente de J (tem a perda soft-L1 e os termos de
aperto), por isso a descida de J não é garantida. Na prática J desce, e o algoritmo guarda
sempre a melhor solução vista, para nunca devolver um resultado pior do que um anterior.

**Annealing do ruído.** Uma caixa inicial pode estar afastada da verdadeira mais do que o
ruído. Com o σ verdadeiro, os seus pontos pareceriam outliers e a caixa nunca seria
corrigida. As primeiras iterações usam por isso uma escala de ruído inflacionada, que
decresce geometricamente até σ:

$$
\sigma_t = \sigma \cdot \max\big(1,\; 3 \cdot 0{,}6^{\,t}\big) \quad\Rightarrow\quad 3\sigma,\; 1{,}8\sigma,\; 1{,}08\sigma,\; \sigma,\; \sigma,\; \ldots
$$

É a mesma ideia do *simulated annealing* e do *deterministic annealing*: começar com
tolerância larga para capturar a estrutura grossa, e apertar para afinar. J é sempre calculado
com o σ verdadeiro, para que as iterações sejam comparáveis.

**Paragem** (quando já se usa o σ verdadeiro), pelo primeiro destes critérios:

- **Estabilidade:** menos de 0,2% dos pontos mudam de caixa e nenhum parâmetro se move mais
  de 0,25σ.
- **Estagnação:** J melhora menos de 0,1% durante duas iterações seguidas. Este critério evita
  oscilações pequenas sem fim.
- **Limite:** 15 iterações.

Cada iteração pode ficar guardada (caixas, etiquetas, J), o que permite visualizar a evolução
passo a passo.

---

## 10. Número de caixas: adicionar, fundir, remover

A inicialização pode falhar caixas ou propor caixas a mais. Depois do primeiro Lloyd, o
algoritmo faz rondas de três operações. Cada uma só é aceite se o J final, depois de um novo
Lloyd, for menor:

- **Adicionar.** Procuram-se patches planares apenas entre os pontos que nenhuma caixa
  explica. Com eles constroem-se candidatos: pares e triplos que incluam pelo menos um
  patch novo, e candidatos de um só patch mais os pontos por explicar atrás dele.
  Experimenta-se o melhor, segundo o mesmo critério de seleção da secção 6. Isto recupera
  caixas muito tapadas, cujas faces não formaram patches na primeira passagem.
- **Fundir.** Uma caixa pode sair partida em duas, por exemplo quando outra a tapa ao meio.
  Se duas caixas forem paralelas (ângulo entre referenciais, módulo as 24 simetrias, abaixo
  de 4°) e estiverem próximas, experimenta-se substituí-las pela caixa que as envolve. A
  substituição só se tenta se essa caixa não tiver pontos de superfície dentro nem
  sobrepuser outras caixas.
- **Remover.** Calcula-se J sem cada uma das caixas. Se o melhor destes valores for menor do
  que o J atual, a caixa sai.

As rondas repetem-se até uma ronda não mudar nada, ou no máximo 5 vezes. O ângulo entre dois
referenciais, módulo as simetrias da caixa, é:

$$
\theta(R_a, R_b) = \min_{P \in \mathcal{S}} \arccos\frac{\mathrm{tr}(R_a^\top R_b P) - 1}{2}
$$

onde 𝒮 são as 24 matrizes de permutação com sinais e determinante +1.

---

## 11. Implementação: Rust e Python

### 11.1 Duas implementações do mesmo algoritmo

O algoritmo foi escrito primeiro em Python (NumPy/SciPy) e depois passado para Rust. As duas
versões convivem no mesmo projeto:

- a **biblioteca Rust** é a principal. É compilada com **maturin** e **PyO3** num módulo
  nativo Python, e `import cuboid_seg` usa-a por omissão. Também se usa a partir de Rust
  (`cuboid_seg::pipeline::segment_cuboids`) ou pela linha de comandos;
- a **sub-biblioteca `cuboid_seg.pure_python`** é o código Python original, com a mesma API.
  Serve de referência legível, de base de comparação nos testes e no benchmark, e de
  alternativa quando não há Rust (`segment_cuboids(..., backend="python")`).

O que é dados (parâmetros, tipos de resultado) é partilhado; o que é lógica existe nas duas.
A visualização, as métricas, os testes e as ferramentas são Python e servem às duas.

**Equivalência.** O porte segue o Python passo a passo, incluindo os detalhes que mudam
resultados: as mesmas fórmulas e ordem dos resíduos, a mediana e o percentil linear do
NumPy, o arredondamento para par na subamostragem, o primeiro mínimo no `argmin`, a rotação
a partir do vetor de rotação calculada como no SciPy, e o solver `trf` do SciPy (secção 8). As
únicas diferenças vêm do gerador aleatório (o espaçamento é estimado sobre uma amostra
sorteada; o Rust não usa o gerador do NumPy, por isso s difere ~1%) e de arredondamentos na
última casa decimal. Nos testes, as duas versões dão o mesmo número de caixas, o mesmo J até
~10⁻⁹ relativo e 100% das etiquetas iguais; nas 20 cenas do relatório de benchmark, a pior
concordância de etiquetas é 99,8%.

### 11.2 Paralelismo e determinismo

A versão Rust paraleliza (com `rayon`) as partes em que o trabalho se divide em tarefas
independentes: a PCA das vizinhanças, as distâncias entre patches, a construção e o custo dos
candidatos, o ganho de cada candidato no guloso e os arranques múltiplos, a atribuição dos
pontos, as colunas do Jacobiano e o reajuste das caixas no Lloyd. O region growing (uma BFS)
e as decisões de adicionar, fundir e remover são sequenciais.

O número de threads controla-se por chamada (`threads=`), para todo o processo
(`set_num_threads`, variável `CUBOID_SEG_THREADS`) e nos testes (`pytest --threads N`). O
resultado **não depende do número de threads**: nenhuma soma é repartida entre threads de
forma variável, e as escolhas feitas em paralelo são comparadas depois por ordem fixa. Há um
teste que o verifica.

### 11.3 Desempenho

Medido com `python tools/report.py --threads 1,2` em 20 cenas sintéticas (de 1 a 4 caixas, entre
~16 000 e ~62 000 pontos), numa máquina Linux x86-64 de 2 núcleos. Os tempos são da
chamada completa a `segment_cuboids` a partir do Python; o Rust corre no mesmo processo,
através dos bindings.

| | Python puro | Rust, 1 thread | Rust, 2 threads |
|---|---:|---:|---:|
| Tempo total das 20 cenas | 179,0 s | 26,8 s | 15,1 s |
| Aceleração face ao Python (mediana por cena) | — | 5,5× | 9,2× |
| Aceleração face ao Python (intervalo) | — | 4,1–9,7× | 6,3–17,9× |
| Exemplo das três caixas (31 244 pontos) | 6,19 s | 1,06 s | 0,57 s |

| Etapa (soma das 20 cenas) | Python puro | Rust, 1 thread | Rust, 2 threads | Aceleração (2 threads) |
|---|---:|---:|---:|---:|
| Pré-processamento | 7,2 s | 2,9 s | 1,7 s | 4,1× |
| Patches planares | 7,8 s | 0,18 s | 0,19 s | 41× |
| Inicialização | 90,5 s | 6,9 s | 3,6 s | 25× |
| Lloyd | 39,8 s | 9,5 s | 5,3 s | 7,5× |
| N.º de caixas | 33,7 s | 8,1 s | 4,8 s | 7,1× |

![Tempo de cada etapa, somado nas 20 cenas, em Python puro e em Rust com 1 e 2 threads](img/benchmark_etapas.png)

- **Onde o Rust ganha mais:** no region growing (41×), que em Python é um ciclo sobre pontos
  (o único sítio onde a vetorização do NumPy não ajuda), e na inicialização (25×), onde o
  Python cria muitos objetos pequenos (candidatos, matrizes de custo, grelhas de
  sobreposição).
- **Onde ganha menos:** no Lloyd e na contagem de caixas (~7×), dominados pelo ajuste de cada
  caixa. Aí o Python já passa quase todo o tempo dentro do SciPy (código compilado), e as duas
  versões fazem o mesmo número de avaliações dos resíduos para o Jacobiano por diferenças
  finitas. Um Jacobiano analítico seria o próximo ganho grande (secção 13).
- **Threads:** passar de 1 para 2 threads acelera 1,76× (mediana; entre 1,45× e 1,94×). Não chega a 2× porque o
  region growing e as decisões sobre o número de caixas são sequenciais.
- **Resultados iguais:** nas 20 cenas, o Rust e o Python encontram o mesmo número de caixas, e
  a pior concordância de etiquetas é 99,8% (uma cena com metade da densidade; nas outras 19 é
  100%).

---

## 12. Resultados experimentais

Com a penalização por caixa aumentada para β = 12,25 × 1000, o algoritmo encontrou o número
certo de caixas em 13 de 16 aglomerados multi-vista sintéticos, com 99,4% dos pontos bem
atribuídos (mediana) e erros medianos de 0,5 mm no centro, 0,06° na rotação e 0,6 mm nas
arestas. Com o β por omissão, só acertou em 4 de 16.

**Protocolo.** (Reproduzível com `python tools/experiments.py`.)

- **Cenas:** 16 aglomerados gerados aleatoriamente por `synthetic.random_cluster`, com 1 a 4
  caixas encostadas (quatro cenas de cada), arestas entre 12 e 50 cm, uma caixa no chão com
  rotação qualquer em torno da vertical e as outras encostadas aos lados ou empilhadas.
- **Nuvem:** cada face é amostrada com 40 000 pontos/m² (cerca de 30 500 pontos por cena) e
  removem-se os pontos de contacto e do chão, como numa digitalização multi-vista.
  Juntam-se ruído gaussiano isotrópico de 2 mm e 1% de outliers uniformes.
- **Métricas:** "pontos bem atribuídos" é a fração de pontos verdadeiros de caixas que
  recebem a caixa certa, depois de emparelhar caixas encontradas e verdadeiras pelo
  algoritmo húngaro. Os erros comparam cada caixa encontrada com a verdadeira emparelhada,
  módulo as 24 simetrias; o erro de aresta é o maior erro de comprimento de aresta da caixa.
- **Condições:** cada linha da tabela muda uma condição em relação à de referência (β
  recomendado), sobre as mesmas 16 configurações de caixas.
- **Implementação:** Rust, 2 threads. A implementação Python dá a mesma tabela (verificado
  nas cenas que falham, abaixo); só o tempo muda.

| Condição | Caixas certas | Pontos bem atribuídos, mediana / pior | Erro mediano: centro / rotação / aresta | Caixas com arestas a < 1 cm | Tempo médio (Rust, 2 threads) |
|---|---|---|---|---|---|
| β por omissão (1837,5) | 4/16 | 82,9% / 58,7% | 0,9 mm / 0,10° / 1,6 mm | 95% | 1,07 s |
| **Referência: β = 12 250** | **13/16** | **99,4% / 73,0%** | **0,5 mm / 0,06° / 0,6 mm** | **92%** | **1,13 s** |
| Ruído de 1 mm | 16/16 | 99,6% / 98,9% | 0,1 mm / 0,02° / 0,3 mm | 100% | 1,23 s |
| Ruído de 5 mm | 14/16 | 97,8% / 73,5% | 1,3 mm / 0,17° / 2,5 mm | 88% | 1,04 s |
| 5% de outliers | 13/16 | 99,4% / 72,8% | 0,5 mm / 0,06° / 0,9 mm | 92% | 1,20 s |
| Metade da densidade (~15 000 pontos) | 16/16 | 99,4% / 81,3% | 0,4 mm / 0,05° / 0,6 mm | 95% | 0,51 s |

**Leitura.**

- **β é o parâmetro decisivo.** Com o valor por omissão aparecem "caixas de ar" nos cantos
  côncavos entre caixas encostadas (secção 13). As caixas verdadeiras continuam bem
  ajustadas (95% com arestas a menos de 1 cm), mas o número de caixas sai errado.
- **Robustez ao ruído e a outliers.** Com 5% de outliers, o resultado não muda, graças ao
  custo truncado. Com 5 mm de ruído (mais do que o espaçamento entre pontos), a precisão
  desce mas o número de caixas mantém-se. Com 1 mm acerta em todas.
- **Densidade.** Com metade dos pontos acerta em todas as cenas e o tempo cai para metade.
  Subamostrar nuvens muito densas é uma forma simples de ganhar velocidade.
- **As três falhas da condição de referência** são de dois tipos, e a implementação Python
  falha exatamente nas mesmas cenas, com as mesmas exatidões (87,3%, 73,0% e 87,1%):
  - *pilhas de caixas com a mesma base* (a pior cena, 73%, na figura abaixo): duas caixas
    empilhadas com secção parecida formam paredes contínuas, e a inicialização escolhe uma
    caixa alta que as cobre às duas, mais um fragmento. O Lloyd não parte caixas, e a fusão
    só junta, por isso o erro fica;
  - *caixas a mais* em cenas de 2 e 4 caixas: uma caixa fragmentada cujos pedaços a fase de
    fusão não junta (5 ou 6 caixas em vez de 4, por exemplo).

![Pior cena da condição de referência: três caixas empilhadas; o resultado tem uma caixa alta que cobre as duas de cima](img/falha_pilha.png)

**Comparação com a versão anterior deste relatório.** A versão 0.1 reportava 15/16 caixas
certas na condição de referência e 5/16 com o β por omissão. Eram outras 16 cenas aleatórias
(o gerador não fazia parte do pacote) e não são reproduzíveis; as conclusões são as mesmas:
β é decisivo, o ruído e os outliers afetam pouco, e as falhas restantes vêm de caixas
fragmentadas ou fundidas. A tabela acima pode agora ser reproduzida exatamente.

Todos os dados são sintéticos: o ruído é gaussiano e independente, e as caixas são perfeitas.
Em nuvens reais, o ruído de registo entre vistas e as caixas imperfeitas devem baixar estes
números.

---

## 13. Limitações e trabalho futuro

**Limitações conhecidas.**

- **Penalização por caixa fixa.** Com atribuição "dura" (cada ponto vai para a face mais
  próxima), acrescentar uma face paralela 1 a 2σ ao lado de uma face verdadeira baixa sempre a
  soma, porque divide o ruído entre dois planos. O ganho cresce com o número de pontos; β não.
  Em nuvens densas aparecem por isso "caixas de ar" encaixadas nos cantos côncavos entre caixas
  encostadas, a menos que β seja aumentado (secção 12).
- **Pilhas de caixas com a mesma base.** Quando duas caixas empilhadas têm secção parecida, as
  suas paredes laterais formam patches contínuos, e uma caixa única que cobre as duas explica
  bem os pontos laterais. O algoritmo não tem uma operação de "partir" uma caixa, só de fundir,
  adicionar e remover (secção 12).
- **Partes escondidas.** Faces de contacto e fundos apoiados no chão não têm pontos. O
  algoritmo devolve a menor caixa compatível com o que é visível; se a caixa real se estender
  para uma zona escondida, os dados não o podem mostrar.
- **Faces coplanares sem junta.** Duas caixas encostadas com faces exatamente alinhadas podem
  admitir outra combinação de caixas que explica os dados igualmente bem. Sem cor ou sem uma
  junta visível, a ambiguidade é real.
- **Caixas muito tapadas ou quase paralelas.** Uma caixa vista só em fragmentos pequenos pode
  não ser encontrada, e duas caixas encostadas quase paralelas (menos de ~3°) podem ser
  confundidas.
- **Modelo rígido.** Assume caixas retangulares perfeitas e opacas; caixas amolgadas, abertas
  ou com abas violam o modelo.
- **Tempo.** Com a versão Rust, um aglomerado de ~30 000 pontos leva cerca de 1 s em 2 núcleos
  (5–8 s em Python). O que resta de mais caro é o Lloyd, dominado pelo Jacobiano por diferenças
  finitas, e as partes sequenciais (region growing, decisões sobre o número de caixas), que não
  ganham com mais threads.
- **Validação.** Todos os resultados são em dados sintéticos; falta validar com nuvens reais.

**Trabalho futuro.**

1. **Atribuição suave (EM).** Trocar o mínimo por uma mistura, −log Σₖ πₖ exp(−Eₖ/2). Numa
   mistura, uma componente duplicada não dá ganho, o que remove a causa das caixas fantasma e
   torna β menos crítico.
2. **Partir caixas.** Uma operação simétrica da fusão: dividir uma caixa ao longo de uma
   descontinuidade nas suas faces (por exemplo, uma aresta horizontal visível a meio de uma
   parede) e aceitar se J descer. Resolveria as pilhas com a mesma base.
3. **Penalização adaptativa**, ligada à densidade ou a um critério de informação calibrado.
4. **Cor como pista secundária**, para separar faces coplanares de caixas diferentes. Foi
   testada numa versão anterior e resolvia esse caso.
5. **Rapidez:** Jacobiano analítico em `optimization.rs` (elimina 9 avaliações dos resíduos por
   iteração), subamostragem por voxels e seleção com menos pares.
6. **Dados reais:** calibrar β e as tolerâncias com nuvens de sensores, e medir o efeito do
   ruído de registo entre vistas.
