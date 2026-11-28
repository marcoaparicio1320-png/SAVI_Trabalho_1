# Guia do código — cuboid_seg

*Versão 0.2 · Rust (biblioteca principal) + Python (API, sub-biblioteca de referência, visualização, testes)*

Este guia explica, ficheiro a ficheiro e função a função, como o projeto `cuboid_seg`
implementa o algoritmo. A teoria (porquê cada passo, as fórmulas e a sua dedução) está
no documento companheiro, o [Relatório — Segmentação de cuboides por Lloyd
generalizado](relatorio.md); aqui o foco é o código.

O algoritmo existe em duas implementações que fazem exatamente o mesmo:

- **Rust**: a biblioteca principal. É compilada pelo **maturin** com **PyO3** num módulo
  nativo, `cuboid_seg._core`, e é o que `import cuboid_seg` usa por omissão. Também pode
  ser usada diretamente a partir de Rust, ou pela linha de comandos.
- **Python puro** (`cuboid_seg.pure_python`): a sub-biblioteca. É o código original em
  NumPy/SciPy, com a mesma API. Usa-se se quisermos: como referência legível, para
  comparar resultados e tempos, ou numa máquina sem Rust.

Tudo o resto (parâmetros, tipos de resultado, dados sintéticos, visualização, métricas,
testes, relatório de benchmark) é Python e serve às duas.

---

## 1. Como ler este guia

**Pré-requisitos.** Python 3.9+ com NumPy (operações vetorizadas sobre matrizes N × 3) e
noções de SciPy (`cKDTree`, `least_squares`); Rust ao nível de ler `struct`, `impl`,
iteradores e `Option`; álgebra linear de mestrado: rotações, valores e vetores próprios,
SVD.

**Ordem de leitura recomendada.**

1. `examples/example.py`: o pacote a funcionar de ponta a ponta (secção 4).
2. `segment_cuboids_with` em `src/pipeline.rs` (ou `segment_cuboids` em
   `pure_python/pipeline.py`): o índice de todo o algoritmo, em cerca de 60 linhas.
3. `src/cuboid.rs` e `src/pipeline/assignment.rs`: a geometria e o custo, as duas peças
   de que tudo depende.
4. `lloyd.rs`, `optimization.rs` e `least_squares.rs`: o coração iterativo.
5. `preprocessing.rs`, `patches.rs` e `initialization.rs`: de onde vêm as caixas iniciais.
6. O resto de `pipeline.rs`: adicionar, fundir e remover caixas.
7. `src/python.rs` e `python/cuboid_seg/__init__.py`: como o Rust chega ao Python.

Cada módulo Rust tem o seu gémeo Python com o mesmo nome e as mesmas funções. Quem
conhece melhor Python pode ler primeiro `pure_python/*.py`, que é mais curto, e depois o
ficheiro Rust correspondente.

**Como cada ficheiro está escrito.** Todos começam com um comentário de módulo (`//!` em
Rust, docstring em Python) que resume as fórmulas que usam; as funções têm documentação
curta e comentários nas linhas menos óbvias. Este guia não repete o código linha a linha:
diz o que cada função recebe, o que devolve, como funciona por dentro e onde é usada.

---

## 2. Organização do projeto

O repositório é um projeto misto do maturin: a crate Rust está na raiz e o pacote Python
em `python/cuboid_seg/`.

```
cuboid_seg/
  Cargo.toml, Cargo.lock      crate Rust "cuboid_seg" (rlib + cdylib)
  pyproject.toml              pacote Python, construído pelo maturin
  src/                        a biblioteca principal (Rust)
    lib.rs                      módulos
    cuboid.rs                   Cuboid e distâncias às faces finitas
    stats.rs                    mediana, percentil e subamostra iguais ao NumPy
    pipeline.rs                 SegmentationParams, segment_cuboids, adicionar/fundir/remover
    pipeline/preprocessing.rs   espaçamento, ruído, normais e curvatura
    pipeline/patches.rs         patches planares (region growing)
    pipeline/initialization.rs  candidatos a caixa e seleção
    pipeline/assignment.rs      custo de cada ponto e atribuição
    pipeline/optimization.rs    ajuste de uma caixa (9 parâmetros)
    pipeline/least_squares.rs   mínimos quadrados "trf" (porte do SciPy)
    pipeline/lloyd.rs           iteração atribuir <-> reajustar
    python.rs                   bindings PyO3 (só com a feature "python")
    io.rs, main.rs              linha de comandos (.npy/texto -> JSON)
  python/cuboid_seg/          a API Python
    __init__.py                 API sobre o Rust (segment_cuboids, Cuboid, threads, ...)
    _core.*.so / .pyd           o módulo nativo (gerado pelo maturin)
    params.py                   SegmentationParams (partilhado)
    results.py                  SegmentationResult, Assignment, Patch, Snapshot (partilhados)
    constants.py                numeração das faces e arestas (partilhada)
    synthetic.py                nuvens sintéticas
    visualization.py            figuras Matplotlib e janelas Open3D
    metrics.py                  erros vs verdade, concordância entre segmentações
    pure_python/                a sub-biblioteca (mesmos módulos que src/pipeline/)
  tests/                      pytest: conftest.py, test_cuboid_seg.py, test_rust.py
  examples/example.py         o exemplo das três caixas
  tools/report.py             relatório HTML de erros e benchmark
  tools/experiments.py        reproduz a tabela de resultados do Relatório
  docs/                       este guia e o Relatório
```

| Rust | Linhas | Python puro | Linhas | Papel |
|---|---:|---|---:|---|
| `pipeline.rs` | 723 | `pipeline.py` | 276 | Ponto de entrada e número de caixas |
| `pipeline/initialization.rs` | 773 | `initialization.py` | 348 | Candidatos e seleção |
| `python.rs` | 705 | — | — | Bindings PyO3 |
| `cuboid.rs` | 423 | `cuboid.py` | 169 | Classe Cuboid e distâncias |
| `pipeline/least_squares.rs` | 375 | (SciPy) | — | Solver de mínimos quadrados |
| `pipeline/optimization.rs` | 280 | `optimization.py` | 158 | Ajuste de uma caixa |
| `pipeline/patches.rs` | 261 | `patches.py` | 119 | Region growing |
| `pipeline/preprocessing.rs` | 243 | `preprocessing.py` | 69 | Escalas e normais |
| `pipeline/assignment.rs` | 225 | `assignment.py` | 68 | Custos e atribuição |
| `pipeline/lloyd.rs` | 222 | `lloyd.py` | 102 | Iteração de Lloyd |
| `stats.rs` | 101 | (NumPy) | — | Estatísticas compatíveis com NumPy |

O Rust é mais comprido porque não tem a vetorização do NumPy (os ciclos são explícitos) e
porque inclui o que no Python vem do SciPy: o solver de mínimos quadrados, o fecho
convexo e os percentis.

---

## 3. Mapa dos módulos

```mermaid
flowchart TB
    U["Python: cuboid_seg.segment_cuboids()"] -->|"backend='rust' (omissão)"| B["python.rs → _core"]
    U -->|"backend='python'"| PP["pure_python.segment_cuboids()"]
    B --> S["pipeline::segment_cuboids_with"]
    S --> PRE[preprocessing] --> PAT[patches] --> INI[initialization] --> LL[lloyd]
    S --> NB["adicionar / fundir / remover<br/>(pipeline.rs)"]
    NB --> LL
    NB --> PAT
    NB --> INI
    INI --> ASG[assignment]
    LL --> ASG
    LL --> OPT[optimization] --> LSQ[least_squares]
    ASG --> CUB[cuboid]
    OPT --> CUB
    INI --> CUB
    PRE --> ST[stats]
    OPT --> ST
    INI --> ST
```

Cada seta significa "chama" ou "usa". `segment_cuboids_with` chama as quatro etapas da
linha do meio por esta ordem e depois as rondas de adicionar, fundir e remover, que voltam
a usar o region growing, os candidatos e o Lloyd. A inicialização e o Lloyd usam o custo de
`assignment`; o Lloyd usa também o ajuste de `optimization`. Todos usam `Cuboid` e
`SegmentationParams`. A sub-biblioteca Python tem exatamente o mesmo grafo, com
`least_squares` do SciPy no lugar de `least_squares.rs`.

---

## 4. Instalar e primeiro contacto

### Compilar e instalar

Precisa de Rust ≥ 1.89 ([rustup](https://rustup.rs)) e Python ≥ 3.9.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install maturin
maturin develop --release        # compila o Rust e instala cuboid_seg neste ambiente
# ou: pip install .              # o mesmo, construindo uma wheel
pip install matplotlib pytest     # visualização e testes
```

`maturin develop` instala em modo editável: os ficheiros Python podem ser alterados sem
reinstalar, mas qualquer alteração ao Rust precisa de novo `maturin develop --release`.
Sem `--release` o Rust fica 10–30× mais lento.

O Rust também se usa sozinho:

```bash
cargo test --release                                  # testes unitários do Rust
cargo run --release -- pontos.npy --out res.json      # linha de comandos
```

### example.py

O exemplo constrói três caixas encostadas, gera uma nuvem sintética, segmenta-a e
guarda figuras. Corre com `python examples/example.py` (opções `--threads N` e
`--backend python`).

```python
import numpy as np
from cuboid_seg import Cuboid, SegmentationParams, segment_cuboids
from cuboid_seg.synthetic import place_on_face, touching_boxes_cloud
from cuboid_seg.visualization import plot_pipeline, visualize_segmentation

# 1. Dados de teste: A no chão, B encostada à face +x de A, C em cima de A
A = Cuboid.from_rotvec(
    center=[0, 0, 0.15], rotvec=[0, 0, 0.4], half_extents=[0.20, 0.15, 0.15]
)
B = place_on_face(A, face=0, half_extents=[0.12, 0.10, 0.10], offset=(0.0, -0.05))
C = place_on_face(
    A, face=4, half_extents=[0.10, 0.08, 0.06], spin_deg=25, offset=(-0.05, 0.02)
)
points, true_labels = touching_boxes_cloud([A, B, C], np.random.default_rng(0))

# 2. Segmentar (nuvens multi-vista densas: penalização maior por caixa)
params = SegmentationParams(box_penalty=12.25 * 1000)
result = segment_cuboids(points, params, verbose=True)  # Rust, todos os núcleos
# segment_cuboids(points, params, threads=1)                      # Rust, 1 thread
# segment_cuboids(points, params, backend="python")               # Python puro

# 3. Usar o resultado
for k, box in enumerate(result.cuboids):
    print(box.center, box.dimensions, len(result.points_of(k)))

# 4. Ver
plot_pipeline(points, result, path="example_pipeline.png", gt_labels=true_labels)
visualize_segmentation(points, result, path="example_result.png", show_normals=True)
```

O que se vê no terminal (Rust, 1 thread):

```
31244 points, spacing 0.003303, sigma 0.001745
14 planar patches -> 4 initial boxes
Lloyd: 6 iterations, J = 93270, 4 boxes, 340 outliers
round 1: removed box 3 (J 93270 -> 83473)
final: 3 boxes, 347 outliers, J = 83473
[rust, 1 thread(s)] 1.003 s: {'preprocessing': 0.138, 'patches': 0.007, 'initialization': 0.262, 'lloyd': 0.398, 'number_of_boxes': 0.198}
```

Linha a linha: o pacote mede as escalas dos dados (espaçamento 3,3 mm, ruído 1,7 mm),
encontra 14 faces planas e propõe 4 caixas. Depois do Lloyd sobram 4 caixas, e a fase de
remoção descobre que sem a caixa 3 o custo J desce, pelo que a retira. O resultado final
tem 3 caixas e 347 outliers (cerca de 1% de pontos espúrios que a nuvem sintética inclui
de propósito). A última linha dá o tempo de cada etapa: o mesmo exemplo leva cerca de
5–6 s com `backend="python"`, e a saída do log é a mesma (J = 83473 nas duas).

![As etapas no exemplo das três caixas](img/exemplo_pipeline.png)

O que `segment_cuboids` devolve (`SegmentationResult`, em `results.py`):

| Atributo | Conteúdo |
|---|---|
| `cuboids` | Lista de `Cuboid`; cada uma tem `center`, `rotation`, `half_extents`, `dimensions` |
| `labels` | Vetor (N,): caixa de cada ponto, −1 = outlier |
| `faces` | Vetor (N,): face (0–5) de cada ponto, −1 = outlier |
| `n_boxes`, `points_of(k)` | Número de caixas; índices dos pontos da caixa k |
| `sigma`, `spacing`, `normals` | Escalas e normais usadas |
| `patches`, `patch_labels`, `initial_cuboids` | Estado da inicialização, para diagnóstico |
| `history` | Uma `Snapshot` por iteração de Lloyd (caixas, etiquetas, J) |
| `objective`, `log` | J final e os passos em texto |
| `timings`, `total_seconds` | Segundos de cada etapa e o total |
| `backend`, `threads` | `"rust"` ou `"python"`, e quantas threads o Rust usou |

As caixas são objetos `cuboid_seg.Cuboid` (a classe Rust) com o backend Rust e
`cuboid_seg.pure_python.Cuboid` com o Python puro. Têm os mesmos atributos e métodos,
por isso o código que usa o resultado não precisa de saber de onde veio.

---

## 5. Convenções usadas em todo o código

Estas regras repetem-se em todos os ficheiros; conhecê-las torna o resto muito mais fácil
de ler.

- **Pontos são linhas (Python) e `Point3` (Rust).** Uma nuvem em Python é sempre um
  `np.ndarray` (N, 3), um ponto por linha, e as transformações aparecem na forma
  "vetor-linha": q = Rᵀ(p − t) escreve-se `Q = (P - t) @ R`. Em Rust uma nuvem é um
  `&[Point3<f64>]` e as mesmas fórmulas escrevem-se ponto a ponto, na forma de vetor-coluna
  do `nalgebra`: `rotation.inverse_transform_vector(&(p - center))`.
- **Colunas de R = eixos da caixa.** `R[:, j]` (Python) ou `rotation.matrix().column(j)`
  (Rust) é o eixo local j em coordenadas do mundo.
- **Faces numeradas de 0 a 5**, pela ordem +x, −x, +y, −y, +z, −z: f = 2j + (0 se s = +1,
  senão 1). Em Python, `FACE_AXES = [0,0,1,1,2,2]` e `FACE_SIGNS = [+1,−1,+1,−1,+1,−1]`
  (`constants.py`) servem de índices vetorizados; em Rust, `FACES[f]` é um `FaceInfo { axis,
  sign, name }`.
- **"Nada" é −1 em Python e `None` em Rust.** `labels`, `faces` e `patch_labels` são
  `Vec<Option<usize>>` no Rust; os bindings convertem `None` em −1.
- **Vetorização em Python, ciclos e paralelismo em Rust.** O Python calcula os custos de
  todos os pontos para todas as faces numa matriz (N, 6) de uma vez. O Rust percorre os
  pontos com iteradores, e os ciclos pesados correm em paralelo com `rayon` (secção 17).
- **Compatibilidade com o NumPy.** `stats.rs` reproduz `np.median`, `np.percentile` (método
  linear) e `np.linspace(...).round()` (arredondamento para par), para que as extensões
  robustas e as subamostras sejam iguais nas duas implementações.
- **Escalas relativas.** Nenhuma tolerância está em metros. Todas são múltiplos do
  espaçamento `spacing` ou do ruído `sigma`, medidos nos dados, por isso o código funciona
  igual em mm ou em m.
- **Estruturas de dados sem lógica escondida.** `Cuboid`, `Patch`, `Candidate`,
  `Assignment`, `Snapshot`, `LloydResult` e `SegmentationResult` são `struct` em Rust e
  `@dataclass` em Python, com campos com o mesmo nome.
- **Parâmetros num só objeto.** As funções recebem `params: &SegmentationParams`
  (abreviado `p` dentro delas) em vez de dezenas de argumentos.
- **Funções internas.** Em Python começam por `_` (`_greedy`, `_try_add`); em Rust não são
  `pub` (`orient_pair`, `Context::try_add`). As restantes podem ser usadas diretamente, por
  exemplo para experimentar só a atribuição com caixas conhecidas.
- **Argumentos só por nome.** Em Python, os argumentos depois de `*` (`sigma=...,
  spacing=...`) têm de ser dados por nome, o que evita trocar dois números sem dar por isso.
  Os bindings mantêm as mesmas assinaturas.

---

## 6. `SegmentationParams`: todos os parâmetros

Existe uma vez em cada lado, com os mesmos campos e os mesmos valores por omissão:

- **Python:** um `@dataclass` em `python/cuboid_seg/params.py`, partilhado pelas duas
  implementações. Cria-se com os valores por omissão e muda-se só o necessário:
  `SegmentationParams(box_penalty=12250, max_iter=20)`.
- **Rust:** uma `struct` em `src/pipeline.rs`, com `#[derive(Serialize, Deserialize)]` e
  `#[serde(default)]`. A API Python converte o dataclass em JSON
  (`_params_json` em `__init__.py`), e o Rust lê-o, com os campos que faltam a tomar o
  valor por omissão. O único nome diferente é `knn_normals` (Python) ↔ `knn_k` (Rust),
  aceite pelos dois nomes. O Rust tem mais um campo, `noise_sample_size` (pontos sorteados
  para estimar o espaçamento, 5000, fixo em Python).

O teste `test_default_params_match_python` garante que os valores por omissão coincidem.
`SegmentationParams::validate()` (Rust) recusa valores que de outra forma só falhariam
dentro do pipeline: uma perda robusta desconhecida, `knn_k < 3`, `max_iter = 0`, escalas
não positivas. Os bindings transformam o erro num `ValueError`.

Os campos estão agrupados pela etapa onde são usados:

| Grupo | Exemplos | Usado em |
|---|---|---|
| Escalas | `spacing`, `sigma` (None = estimar), `sigma_floor_spacing` | `pipeline` |
| Normais | `knn_normals` / `knn_k` = 20 | `preprocessing` |
| Patches | `patch_angle_deg` = 12, `patch_dist_sigmas` = 3, `min_patch_points` = 40 | `patches` |
| Candidatos | `perpendicular_tol_deg`, `max_overlap`, `n_starts` | `initialization` |
| Atribuição | `normal_weight` = 4, `outlier_sigmas` = 3,5 | `assignment` |
| Otimização | `robust_loss`, `tightness_weight`, `max_points_opt`, `max_nfev` | `optimization` |
| Lloyd | `max_iter`, `anneal_start`, `anneal_decay`, `min_box_points` | `lloyd` |
| N.º de caixas | `box_penalty`, `max_add_rounds`, `merge_angle_deg` | `pipeline` |
| Reprodutibilidade | `seed` | `preprocessing`, `patches` |

Há duas grandezas calculadas, que vários módulos usam:

- `outlier_cost` = `outlier_sigmas`² (12,25): o custo c_out de um outlier;
- `penalty_per_box` = `box_penalty`, ou, se for `None`, c_out × `min_box_points` (12,25 ×
  150 = 1837,5): a penalização β por caixa.

O parâmetro mais importante na prática é `box_penalty`. Em nuvens multi-vista densas
(dezenas de milhares de pontos) o valor por omissão deixa aparecer caixas fantasma;
12,25 × 1000 resolve-o (ver Relatório, secção 11).

---

## 7. `cuboid.rs` / `pure_python/cuboid.py`: a caixa e as distâncias

**Constantes.** `FACES` (eixo, sinal e nome de cada face), `N_FACES = 6` e `EDGES` (as 12
arestas como pares de índices de cantos, para desenhar). Em Python estão em
`constants.py`.

**Funções soltas.**

- `face_index(axis, sign)`: converte (j, s) no número da face.
- `is_rotation(R, atol)`: verifica RᵀR = I e det R = +1.
- `project_to_rotation(M)`: devolve a rotação mais próxima de uma matriz M qualquer
  (Procrustes ortogonal). Faz a SVD M = USVᵀ e devolve U·diag(1, 1, det(UVᵀ))·Vᵀ. O termo
  det(UVᵀ) troca o sinal da última coluna se for preciso, para nunca devolver uma reflexão.
  Usada pela construção das caixas e pela inicialização.
- `rotation_from_rotvec(w)` (só Rust): a matriz de rotação de um vetor de rotação,
  calculada como no SciPy (`Rotation.from_rotvec(w).as_matrix()`): por um quaternião
  unitário, com série de Taylor de sin(θ/2)/θ para ângulos pequenos. Assim o otimizador
  vê exatamente a mesma função nas duas implementações.

**A estrutura `Cuboid`.** Campos: `center` (t), `rotation` (R, um `Rotation3`),
`half_extensions` (h; em Python `half_extents`), `label` (índice no resultado) e
`face_support` (pontos observados em cada face, preenchido pela atribuição).

- `Cuboid::new(center, rotation, half_extensions)` → `Result<Cuboid, CuboidError>`: o
  construtor com validação, equivalente ao `__post_init__` do Python. Recusa valores não
  finitos, rotações inválidas (tolerância 10⁻⁶) e meias-dimensões ≤ 10⁻⁹, e limpa o
  pequeno erro numérico de R projetando-a com `project_to_rotation`. Os bindings
  transformam o `CuboidError` num `ValueError`.
- `from_rotvec(center, rotvec, half_extents)`: construtor a partir de um vetor de rotação
  (eixo × ângulo, em radianos).
- `dimensions()`, `rotvec()`, `volume()` e `face_areas()`: grandezas derivadas.
  `face_areas` devolve a área de cada face, usada para amostrar pontos proporcionalmente
  à área.
- `point_to_local(p)` / `point_to_world(q)` (um ponto) e `to_local` / `to_world`
  (iteradores sobre uma nuvem): as duas mudanças de coordenadas, q = Rᵀ(p − t) e p = Rq + t.
- `corners()`: os 8 cantos. O canto k tem sinais dados pelos bits de k (k & 1, k & 2,
  k & 4), um truque compacto para gerar todas as combinações ±. Em Rust a conta faz-se em
  `f64`: com `usize`, `0 * 2 - 1` dava *underflow* (era um bug da primeira versão Rust).
- `edges()`, `face_normals()` (s·R[:, j] para cada face) e `face_centers()`.

**`local_face_squared_distances(q)`, a função mais importante do projeto.** Para um ponto
em coordenadas locais, devolve as distâncias ao quadrado às 6 faces finitas:

```rust
let excess_sq = (q.abs() - h).sup(&Vector3::zeros()).map(|v| v * v); // quanto passa além de cada eixo
let total = excess_sq.sum();
std::array::from_fn(|f| {
    let (j, s) = (FACES[f].axis, FACES[f].sign);
    (q[j] - s * h[j]).powi(2)          // distância ao plano da face
        + total - excess_sq[j]          // soma sobre l ≠ j
})
```

O truque está na última linha: a soma sobre os dois eixos l ≠ j calcula-se como a soma
total dos três excessos menos o excesso no eixo j da face. A versão Python faz o mesmo
para N pontos de uma vez (`face_sq_distances(P)`, matriz (N, 6)), com `FACE_AXES` como
índice. `face_squared_distances(points)` é o iterador Rust sobre uma nuvem.

`signed_distance_point(p)` / `cuboid_signed_distance(points)`: distância com sinal ao
sólido (negativa dentro). Com d = |q| − h devolve ‖max(d, 0)‖ + min(maxₗ dₗ, 0). Usada para
saber se pontos estão dentro de uma caixa, se duas caixas se sobrepõem e quão longe estão
uma da outra.

A classe Python `cuboid_seg.Cuboid` é esta estrutura exposta pelo PyO3 (secção 16), com os
nomes Python: `face_sq_distances`, `signed_distance`, `to_local`, `to_world`, `copy`.

---

## 8. `preprocessing.rs`: escalas e normais

Em Rust, o pré-processamento está agrupado numa estrutura, `PreprocessedPointCloud`, que
guarda o espaçamento, o ruído estimado, a geometria local e os índices dos pontos de
superfície. As peças:

- `PreprocessedPointCloud::new(points, k, sample, seed, spacing)`: constrói uma única
  árvore k-d (`kiddo::ImmutableKdTree`) e calcula tudo. Se o espaçamento for dado
  (`Some`), não o estima.
- `estimate_spacing(...)` → `f64`: sorteia até `sample` (5000) pontos, procura o vizinho
  mais próximo de cada um (pede k = 2, porque o primeiro vizinho é o próprio ponto) e
  devolve a mediana das distâncias. A semente fixa torna o resultado reproduzível. O
  gerador aleatório do Rust não é o do NumPy, por isso o espaçamento difere ~1% da versão
  Python; não tem efeito visível na segmentação.
- `LocalGeometry::new(points, tree, k)`: a PCA de todas as vizinhanças. Pede os k vizinhos
  de todos os pontos numa consulta em lote e depois, em paralelo, calcula para cada ponto a
  covariância 3 × 3 (`covariance_matrix`) e a sua decomposição (`symmetric_eigen`). A
  normal é o vetor próprio do menor valor próprio, a curvatura é λ₀ / (λ₀ + λ₁ + λ₂) e o
  ruído local é √λ₀.

  Em Python o mesmo faz-se sem ciclos: `np.einsum("nki,nkj->nij", X, X) / k` calcula as N
  covariâncias numa operação e `np.linalg.eigh` decompõe-as todas de uma vez.
- `LocalGeometry` guarda `normals` (N), `curvature` (N), `neighbours` (matriz N × k, que o
  region growing reutiliza; `neighbours_of(i)` dá os vizinhos de i, do mais próximo para o
  mais longe) e `local_sigma` (N).
- `estimate_noise()` → `f64`: a mediana de `local_sigma` na metade mais plana dos pontos,
  vezes √(k/(k−3)).
- `surface_mask(...)`: os pontos cujo 6.º vizinho está a menos de 3× o espaçamento. São os
  pontos "de prova" usados no teste de pontos dentro de caixas, para que outliers soltos
  não invalidem caixas boas. Em Rust devolve índices; em Python, um vetor booleano.

O piso do ruído (σ ≥ 0,25·s, para dados sem ruído) e o σ dado pelo utilizador aplicam-se
em `segment_cuboids_with`.

---

## 9. `patches.rs`: faces planas

- `Patch`: `indices` (índices dos pontos), `normal` (sinal arbitrário), `centroid`, `rms`
  (erro médio quadrático ao plano) e, só em Rust, `diameter` (calculado uma vez ao criar o
  patch). `size()` é o número de pontos.
- `Patch::fit_plane(points)` → (normal, centroide, rms): o plano de mínimos quadrados por
  PCA, o vetor próprio do menor valor próprio da covariância (com divisor n − 1, como
  `np.cov`).
- `Patch::patch_diameter(points)`: a diagonal da caixa envolvente entre os percentis 1 e 99,
  uma medida robusta do tamanho do patch.
- `extract_planar_patches(points, geometry, sigma, spacing, params, mask)` →
  (`Vec<Patch>`, etiqueta de patch de cada ponto). O region growing:
  1. **Estados.** `labels` guarda o estado de cada ponto: −1 livre, −2 proibido (fora de
     `mask`), ≥ 0 o patch a que pertence.
  2. **Limiares.** `seed_ok` e `grow_ok` são os limiares de curvatura (percentis 50 e 85,
     calculados só sobre os pontos ativos).
  3. **Sementes.** Percorre os pontos por curvatura crescente. Cada semente livre abre uma
     região, e uma `VecDeque` (fila) faz a BFS.
  4. **Expansão.** Para cada ponto retirado da fila, os seus vizinhos livres são testados
     (ângulo da normal e distância ao plano da região). Os aprovados recebem a etiqueta e
     entram na fila. Os pontos de curvatura alta entram, mas não propagam.
  5. **Plano da região.** Quando a região atinge `next_refit` pontos, o plano é reajustado
     (`fit_plane`) e o próximo reajuste passa para ×1,6. O sinal da normal nova é alinhado
     com a anterior, para a região não "virar".
  6. **Regiões pequenas.** Com menos de `min_patch_points`, os pontos voltam a livres e são
     marcados em `tried`, para não voltarem a ser sementes da mesma região falhada.

  O argumento `mask` permite correr o mesmo algoritmo só sobre um subconjunto. É assim que
  a fase de adição procura faces entre os pontos ainda por explicar.
- `patch_distances(points, patches, max_query, seed)` → matriz (P, P) da distância mínima
  entre cada par de patches. Cada patch tem a sua árvore k-d, consultada com até 800 pontos
  sorteados do outro patch; os pares são calculados em paralelo. É aproximada, mas
  suficiente para decidir "próximos ou não".

---

## 10. `initialization.rs`: caixas candidatas e seleção

O ficheiro mais longo, dividido em três partes.

### Hipóteses de caixa

- `Candidate`: um `cuboid` e os `patch_ids` que o originaram.
- `orient_pair(points, pa, pb)` → (n_a, n_b): escolhe os sinais das normais que tornam o
  par um canto convexo. Calcula a mediana de n_a · (p − c_a) sobre os pontos de b e, se for
  positiva, inverte n_a (e o mesmo para b).
- `cuboid_from_patches(points, patches, normals_out, spacing, sigma, params, mode)` →
  `Option<Cuboid>`: constrói a caixa a partir de 2 ou 3 patches:
  1. junta as normais numa matriz 3 × 3 (acrescentando n_a × n_b para um par), corrige o
     determinante e obtém R com `project_to_rotation`;
  2. passa os pontos de cada patch para o referencial da caixa;
  3. `axis_of` diz a que eixo cada patch é normal e `side_of` de que lado está;
  4. percorre os eixos, começando pelos que estão contidos em mais patches. Para cada
     eixo, os patches que o contêm dão intervalos de percentis (combinados por interseção
     ou união, consoante `mode: ExtentMode`), e o patch normal ao eixo fixa um lado na
     mediana da sua coordenada;
  5. `keep` vai restringindo os pontos de cada patch aos intervalos já encontrados (corta um
     patch partilhado por duas caixas);
  6. devolve `None` se alguma extensão for infinita ou menor do que o mínimo.
- `generate_candidates(points, patches, spacing, sigma, params, require_new)` →
  `Vec<Candidate>`: constrói as matrizes de proximidade (`patch_distances` e o diâmetro) e
  de perpendicularidade (|n_a · n_b| < sin 12°). `pair_normals` guarda as normais orientadas
  de cada par válido. Cada grupo (par ou triplo) gera as variantes "interseção" e "união",
  ignorando a segunda se for igual à primeira. Os triplos só contam se os três pares
  existirem e concordarem nos sinais. Com `require_new`, só se geram grupos com pelo menos
  um patch novo (usado na fase de adição). Em Rust os grupos são construídos em paralelo,
  mantendo a ordem do Python.
- `min_area_rectangle_angle(U)`: para pontos 2D, devolve o ângulo do retângulo envolvente
  de área mínima. Testa a direção de cada aresta do fecho convexo, porque o retângulo
  ótimo tem sempre um lado sobre uma delas. O Python usa `scipy.spatial.ConvexHull`; o
  Rust tem o seu próprio fecho convexo (`convex_hull`, cadeia monótona de Andrew).
- `candidate_from_single_patch(points, patch, support_idx, ...)` → `Option<Cuboid>`: uma
  caixa a partir de um só patch. Os eixos no plano vêm do retângulo de área mínima, a
  normal é virada para que os pontos de suporte fiquem atrás, e a profundidade é dada pelo
  ponto de suporte mais fundo dentro da "sombra" do patch.

### Testes físicos

- `count_inside(cuboid, points, depth)`: quantos pontos estão a mais de `depth` dentro da
  caixa (distância com sinal < −depth).
- `volume_overlap(a, b, margin)`: fração do volume partilhado. Coloca uma grelha 6×6×6
  (`GRID`) dentro de cada caixa e conta quantos pontos caem dentro da outra; devolve o maior
  dos dois sentidos.

### Seleção

- `Selection::greedy(banned, first)`: o algoritmo guloso de localização de instalações.
  `costs` (C × N) são os custos de cada candidato e `cur` o custo atual de cada ponto. Em
  cada passo, o ganho de cada candidato, Σᵢ max(curᵢ − c_kᵢ, 0), é calculado para todos (em
  paralelo, um candidato por tarefa) e escolhe-se o maior. Ao escolher um candidato,
  excluem-se os que se sobrepõem a ele. Devolve (escolhidos, custos por ponto, J). A
  estrutura `Selection` junta o que é fixo numa chamada (custos, validade, sobreposições,
  β), em vez dos nove argumentos de `_greedy` em Python.
- `select_candidates(points, normals, candidates, sigma, spacing, params, current_costs,
  existing, max_boxes, evidence)`:
  1. calcula a matriz de custos com `point_costs` (um candidato por tarefa);
  2. marca como inválidos os candidatos com demasiados pontos de `evidence` dentro e os que
     se sobrepõem a caixas já existentes (`existing`);
  3. calcula a matriz de sobreposição entre candidatos;
  4. corre o guloso normalmente e depois forçando cada um dos `n_starts` melhores
     candidatos como primeiro (estes arranques correm em paralelo e são comparados pela
     ordem do Python, por isso o resultado é o mesmo);
  5. faz a pesquisa local com `banned`. Devolve os candidatos escolhidos e os custos finais
     por ponto.
- `initialize_cuboids(...)`: `generate_candidates` + `select_candidates`; devolve as caixas
  escolhidas.

---

## 11. `assignment.rs`: custos e atribuição

- `Assignment`: `labels` (N), `faces` (N), `costs` (N) (o custo efetivamente pago, ≤ c_out)
  e `face_support` (K × 6). Tem `n_outliers()` e `counts(K)`, que conta os pontos de cada
  caixa.
- `face_costs(cuboid, points, normals, sigma, normal_weight)` → (N, 6). A fórmula do custo,
  em Python uma linha por termo:

  ```python
  E = cuboid.face_sq_distances(points) / sigma**2
  E = E + normal_weight * (1.0 - np.abs(normals @ cuboid.face_normals().T))
  ```

  Em Rust, a mesma conta para um ponto está em `local_face_costs`, usada pelas três funções
  públicas. O valor absoluto torna o termo da normal indiferente ao sinal.
- `point_costs(cuboid, ..., outlier_cost)` → (N,): o custo de cada ponto se esta fosse a
  única caixa (mínimo sobre as faces, limitado a c_out). É o que a seleção de candidatos usa.
- `assign_points(points, cuboids, normals, sigma, normal_weight, outlier_cost,
  min_face_points)` → `Assignment`: para cada ponto (em paralelo), procura o par (caixa,
  face) mais barato; o primeiro mínimo ganha, como no `np.argmin` do Python. Marca como
  outliers os pontos com custo > c_out e conta os pontos de cada (caixa, face), com as faces
  abaixo de `min_face_points` postas a zero. Em Rust a função não altera as caixas: o
  suporte das faces fica no `Assignment`, e `set_face_support` copia-o para as caixas quando
  é preciso. O binding Python copia-o sempre, para se comportar como a versão Python.
- `objective(assignment, n_boxes, penalty_per_box)` → J = soma dos custos + β·K. É o número
  que todo o algoritmo tenta baixar.

---

## 12. `optimization.rs` e `least_squares.rs`: ajustar uma caixa

### `optimization.rs`

- `RobustLoss` (`Linear`, `Huber`, `SoftL1`, `Cauchy`) e `robust(r, loss, c)`: transforma
  resíduos r em r′ = sign(r)·c·√ρ((r/c)²), com ρ a perda escolhida. Minimizar Σ r′² equivale
  a minimizar Σ c²ρ(r²/c²). Isto permite aplicar a perda robusta só a alguns resíduos (os
  dos pontos), mantendo outros quadráticos (o aperto).
- `stats::even_subsample(n, m)`: m índices igualmente espaçados em [0, n), arredondados como
  no NumPy. É determinístico de propósito: um sorteio diferente em cada iteração fazia o
  Lloyd oscilar.
- `optimize_cuboid(cuboid, points, faces, sigma, spacing, normals, other_points, params)` →
  nova `Cuboid`. A estrutura:
  1. **Preparação** (corre uma vez): subamostra a `max_points_opt` (3000) pontos; calcula
     para cada ponto o eixo j da sua face, o sinal s e os eixos no plano a = (j+1) mod 3 e
     b = (j+2) mod 3; define o vetor inicial x₀ = [t, 0, 0, 0, log(h − h_min)].
  2. **Termos de aperto** (`TightTerm`): `side_counts` (3 × 2) conta quantos pontos há em
     cada lado de cada eixo; os lados com menos de 10 pontos recebem um termo de aperto.
  3. **Pontos de outras caixas** próximos desta, escolhidos uma vez, para o termo de não
     interpenetração.
  4. `unpack(x)` → (t, R, h): R = R₀ · `rotation_from_rotvec(w)`, h = h_min + exp(u).
  5. `residuals(x)` devolve o vetor de todos os resíduos, pela mesma ordem do Python
     (plano, limites a, limites b, normal a, normal b, aperto, interior).
  6. `least_squares_trf(residuals, x0, options)` com `max_nfev = 60` e tolerâncias 10⁻¹⁰.

  Se a caixa tiver menos de 10 pontos, devolve uma cópia sem otimizar.

### `least_squares.rs`

O Python usa `scipy.optimize.least_squares(method="trf", x_scale="jac")`. Não há
equivalente em Rust, por isso este ficheiro é um porte do algoritmo do SciPy para
problemas sem limites (`trf_no_bounds`), com as mesmas regras:

- **Jacobiano** por diferenças finitas progressivas (`jacobian`), com passo
  √ε·max(1, |xᵢ|), como `approx_derivative`. As 9 colunas são calculadas em paralelo.
- **Escala `x_scale="jac"`** (`jac_scale`): as variáveis são escaladas pelas normas das
  colunas do Jacobiano, que nunca diminuem de uma iteração para a seguinte. Isto equilibra
  parâmetros em unidades diferentes (metros, radianos, logaritmos).
- **Subproblema de região de confiança** (`solve_lsq_trust_region`): min ‖J_h p + f‖ com
  ‖p‖ ≤ Δ, resolvido exatamente pela SVD de J_h. Se o passo de Gauss-Newton cabe na região,
  usa-o; senão, encontra o parâmetro de Levenberg-Marquardt α por iterações de Newton sobre
  ‖p(α)‖ = Δ. Como J_h é muito alta (milhares × 9), a SVD faz-se através de uma
  fatorização QR: J_h = QR, e depois SVD da matriz 9 × 9 R.
- **Atualização de Δ** (`update_tr_radius`) pela razão entre a redução real e a prevista, e
  **paragem** (`check_termination`) por `ftol`, `xtol` ou `gtol`, como no SciPy.
- `max_nfev` conta só as avaliações nos pontos de teste, não as do Jacobiano, também como
  no SciPy.

Tem um teste unitário próprio (a função de Rosenbrock). Na prática, o ajuste Rust e o
Python dão o mesmo J até ~10⁻⁹ relativo nos testes.

---

## 13. `lloyd.rs`: a iteração

- `Snapshot`: o estado no início de uma iteração. Campos: `stage` ("init", "add1",
  "merge2", …), `iteration`, cópias das `cuboids`, `labels`, `faces`, `objective` e
  `sigma_used`.
- `LloydResult`: `cuboids`, `assignment`, `objective`, `n_iter`, `converged` e `history`.
- `param_change(old, new)`: o maior movimento entre duas versões de uma caixa — deslocação
  do centro, variação das meias-dimensões, ou ângulo de rotação × maior meia-dimensão (o
  deslocamento de um canto).
- `generalized_lloyd(points, cuboids, normals, sigma, spacing, params, stage,
  keep_history)` → `LloydResult`. Cada iteração `it` faz:
  1. Escala de ruído: s_it = σ · max(1, `anneal_start` · `anneal_decay`^it).
  2. Atribuição com s_it; remove caixas com menos de `min_box_points` pontos e reatribui.
  3. J com o σ verdadeiro: reaproveita a atribuição se s_it = σ, senão calcula outra.
     Guarda uma `Snapshot` (se `keep_history`) e, se J for o melhor até agora, uma cópia das
     caixas.
  4. Testes de paragem (só com o σ verdadeiro): estabilidade (fração de etiquetas que
     mudaram e `last_change`) e estagnação (o contador `stall` sobe sempre que J não melhora
     pelo menos 0,1%).
  5. **Reajuste**: `optimize_cuboid` para cada caixa, com os seus pontos e os das outras
     como `other_points`. Os ajustes das caixas são independentes e correm em paralelo.
     `last_change` guarda o maior movimento.

  No fim devolve as melhores caixas, com uma atribuição fresca (que também atualiza o
  `face_support`). A função nunca altera as caixas que recebe.

  `keep_history = false` (Python: `segment_cuboids(..., history=False)`) não guarda as
  snapshots, o que poupa memória e tempo quando não se vai visualizar a evolução.

---

## 14. `pipeline.rs`: o ponto de entrada

### `segment_cuboids_with(points, params, keep_history)`

A função que tudo chama (`segment_cuboids` é a mesma com `keep_history = true`). Lê-se
como o índice do algoritmo:

```rust
let cloud = PreprocessedPointCloud::new(points, p.knn_k, p.noise_sample_size, p.seed, p.spacing); // escalas e normais
let sigma = p.sigma.unwrap_or(cloud.sigma.max(p.sigma_floor_spacing * spacing));
let evidence = cloud.surface_indices.map(|i| points[i]);                         // pontos de prova
let (patches, patch_labels) = extract_planar_patches(points, geometry, sigma, spacing, p, None); // faces planas
let initial = initialize_cuboids(points, normals, &patches, sigma, spacing, p, evidence);       // caixas iniciais
let res = context.lloyd(&initial, "init");                                        // Lloyd
let res = context.estimate_number_of_boxes(res, &mut history, &mut log);           // adicionar/fundir/remover
```

No fim numera as caixas (`label = k`) e junta tudo num `SegmentationResult`, com o tempo
de cada etapa em `timings`.

### Ajudantes para fundir caixas

- `box_symmetries()`: gera as 24 matrizes de permutação com sinais e determinante +1 (as
  rotações que levam uma caixa nela própria). Ficam guardadas em `SYMMETRIES`.
- `symmetric_angle_deg(a, b)`: o ângulo entre os referenciais de duas caixas, minimizado
  sobre as 24 simetrias. Como arccos é decrescente, basta tomar o máximo do cosseno.
- `merged_box(a, b)`: a caixa, no referencial da maior das duas, que contém os 16 cantos de
  ambas (mínimos e máximos em coordenadas locais).
- `box_gap(a, b, n)`: distância aproximada entre duas caixas. Coloca uma grelha n×n em cada
  face de `a` e toma a menor distância com sinal a `b` (0 se se tocarem).

### O número de caixas

Os dados partilhados pelas três operações (pontos, normais, patches, escalas, …) estão
numa estrutura `Context`. Cada `try_*` devolve um novo `LloydResult` se a alteração baixar
J, ou `None`:

- `try_add`: patches só entre os outliers (`extract_planar_patches(..., Some(&out))`),
  candidatos com pelo menos um patch novo e candidatos de um só patch, escolha de no
  máximo um (`max_boxes = Some(1)`), novo Lloyd com essa caixa a mais.
- `try_merge`: percorre os pares de caixas; filtra pelo ângulo e pela distância; rejeita
  fusões com pontos de prova dentro ou que se sobreponham a outras caixas. Antes de gastar
  um Lloyd, faz uma atribuição rápida (`objective_of`) e salta os casos sem esperança.
- `try_prune`: calcula J sem cada caixa (só atribuição, sem otimizar) e, se o melhor for
  menor, corre o Lloyd sem essa caixa.
- `estimate_number_of_boxes(...)`: o ciclo de rondas. Em cada ronda tenta adicionar;
  depois tenta fundir (se conseguir, passa logo à ronda seguinte); depois tenta remover.
  Para quando uma ronda não muda nada, ou ao fim de `max_add_rounds`. Cada Lloyd aceite
  acrescenta as suas `Snapshot` ao `history`.

---

## 15. `results.py`, `params.py`, `constants.py`: o que é partilhado

Só o que é **dados** é partilhado entre as duas implementações; toda a **lógica** existe
duas vezes (Rust e `pure_python`).

- `results.py`: `SegmentationResult`, `Assignment`, `Patch`, `Snapshot` e `LloydResult`
  como `@dataclass`. A sub-biblioteca Python cria-os diretamente; a API Rust cria-os a
  partir dos dicionários que o `_core` devolve.
- `params.py`: `SegmentationParams` (secção 6).
- `constants.py`: `FACE_AXES`, `FACE_SIGNS`, `FACE_NAMES`, `N_FACES`, `EDGES` e
  `face_index`.

Assim, um `SegmentationResult` tem o mesmo tipo venha de onde vier, e a visualização, as
métricas e os testes funcionam com os dois.

---

## 16. Bindings Python: `src/python.rs` e `python/cuboid_seg/__init__.py`

### Como o maturin junta tudo

`Cargo.toml` declara a biblioteca como `crate-type = ["rlib", "cdylib"]` e uma feature
opcional `python = ["dep:pyo3", "dep:numpy"]`. Só com essa feature é compilado
`src/python.rs`. O `pyproject.toml` diz ao maturin para a ativar
(`features = ["python"]`), para chamar `cuboid_seg._core` ao módulo nativo e para ir buscar
o código Python a `python/`. Sem a feature, `cargo build` e `cargo test` compilam a
biblioteca Rust pura e a linha de comandos, sem precisar de Python.

O PyO3 é compilado com `abi3-py39`: uma só wheel serve para todas as versões do Python
a partir da 3.9.

### `src/python.rs`

- **`PyCuboid`** (`#[pyclass(name = "Cuboid", module = "cuboid_seg")]`) embrulha a
  `Cuboid` do Rust. Os atributos (`center`, `rotation`, `half_extents`, `label`,
  `face_support`, `dimensions`, `rotvec`) devolvem arrays NumPy *novos*: alterar um elemento
  (`box.center[0] = 1`) não muda a caixa, é preciso atribuir o atributo inteiro
  (`box.center = ...`), que é validado. Os métodos têm os nomes da classe Python
  (`face_sq_distances`, `signed_distance`, `to_local`, `to_world`, `corners`, …) e aceitam
  `(3,)` ou `(N, 3)`, como `np.atleast_2d`. Suporta `copy`, `copy.deepcopy` e `pickle`
  (`__reduce__`).
- **Funções**: `segment_cuboids`, `generalized_lloyd`, `assign_points`, `point_costs`,
  `face_costs`, `optimize_cuboid`, `project_to_rotation`, `default_params_json`, e as de
  threads (`set_num_threads`, `get_num_threads`, `max_threads`). Os argumentos que recebem
  caixas aceitam objetos `Cuboid` Rust ou qualquer objeto com `center`, `rotation` e
  `half_extents` (por exemplo uma `pure_python.Cuboid`).
- **Conversões**: os arrays de entrada aceitam qualquer tipo convertível
  (`PyArrayLike2<f64, AllowTypeChange>`: listas, inteiros, float32), e são copiados para
  `Vec<Point3<f64>>`. `Option<usize>` torna-se −1.
- **Parâmetros** chegam como JSON e passam por `validate()`.
- **Erros**: `CuboidError` e parâmetros inválidos dão `ValueError`; índices de face fora de
  0..5 dão `IndexError`.

### `python/cuboid_seg/__init__.py`

A API pública. Tem as mesmas funções que `cuboid_seg.pure_python`, mais `threads=`:

```python
segment_cuboids(points, params=None, verbose=False, *, backend="rust", threads=None, history=True)
assign_points(points, cuboids, normals=None, *, sigma, normal_weight=4.0, ..., threads=None)
optimize_cuboid(cuboid, points, faces, *, sigma, spacing, normals=None, other_points=None, params=None, threads=None)
generalized_lloyd(points, cuboids, normals=None, *, sigma, spacing, params=None, stage="lloyd", history=True, threads=None)
face_costs(...), point_costs(...), objective(...)
set_num_threads(n), get_num_threads(), max_threads()
```

Converte os parâmetros em JSON, chama o `_core` e transforma os dicionários devolvidos nos
dataclasses de `results.py`. `backend="python"` passa a chamada a
`pure_python.segment_cuboids`.

Se o módulo nativo não estiver compilado, o pacote continua a importar: emite um aviso,
`cuboid_seg.Cuboid` passa a ser a classe Python e `cuboid_seg.pure_python` funciona
normalmente; só as funções Rust dão um erro a explicar como compilar. `RUST_AVAILABLE`
diz em que situação se está.

`cuboid_seg.pure_python`, `synthetic`, `visualization` e `metrics` só são importados
quando são usados (`__getattr__` do módulo), por isso `import cuboid_seg` não carrega o
SciPy nem o Matplotlib.

---

## 17. Threads e determinismo

**Controlar o número de threads.** Por ordem de prioridade:

1. o argumento `threads=` de cada função (`segment_cuboids(points, params, threads=4)`);
2. `cuboid_seg.set_num_threads(n)`, o valor por omissão para o resto do processo;
3. a variável de ambiente `CUBOID_SEG_THREADS`, lida ao importar o pacote;
4. senão, todos os núcleos (`0` também quer dizer todos os núcleos).

`result.threads` diz quantas threads foram usadas. Nos testes, `pytest --threads N` (ou
`CUBOID_SEG_THREADS=N pytest`) define o número para a sessão inteira (secção 19).

**Como funciona.** Cada chamada corre dentro de um *pool* `rayon` com o número de threads
pedido (`pool` e `run` em `python.rs`; os pools são criados uma vez por tamanho e
reutilizados) e liberta o GIL enquanto calcula (`py.detach`), por isso outras threads
Python podem continuar a trabalhar. A linha de comandos tem `--threads N`.

**O que corre em paralelo.** A PCA das vizinhanças, as distâncias entre patches, a
construção dos candidatos, os custos dos candidatos, os ganhos do guloso e os arranques
múltiplos, a atribuição dos pontos, as colunas do Jacobiano e o ajuste das caixas no Lloyd.
O resto (region growing, decisões de adicionar/fundir/remover) é sequencial, por isso o
ganho de 1 para 2 threads anda pelos 1,5–1,9× (mediana 1,76× no relatório de benchmark), e
cresce menos a cada thread a mais.

**Determinismo.** O resultado não depende do número de threads (há um teste para isso).
Nenhuma soma de números reais é dividida entre threads de forma variável: o paralelismo é
sempre "cada tarefa calcula o seu valor, e os valores são juntados por ordem fixa". Os
arranques do guloso, que correm em paralelo, são comparados depois pela mesma ordem do
ciclo Python.

---

## 18. `visualization.py`, `synthetic.py` e `metrics.py`

### `visualization.py`

Duas famílias de funções: Matplotlib, que gravam PNG e funcionam sem ecrã, e Open3D, que
abrem janelas interativas onde se pode rodar a cena. Funcionam com resultados das duas
implementações.

| Função | O que faz |
|---|---|
| `plot_pipeline(points, result, path, gt_labels=None)` | 4 painéis: entrada, patches, caixas iniciais, resultado final (+ etiquetas de referência) |
| `visualize_segmentation(points, result, path, backend)` | Resultado final; `backend="open3d"` abre uma janela |
| `plot_iterations(points, result, which, path)` | Uma imagem por `Snapshot` do histórico |
| `plot_objective(result, path)` | J ao longo de todas as iterações; linhas verticais separam rondas |
| `browse_iterations(points, result)` | Janela Open3D: N seguinte, B anterior, F final |
| `show_open3d(cuboids, points, labels)` | Janela Open3D com quaisquer caixas e pontos |
| `label_colours(labels)` | Uma cor por etiqueta, cinzento para −1 (paleta acessível a daltónicos) |
| `o3d_wireframe`, `o3d_face_normals`, `o3d_point_cloud` | Peças Open3D para compor cenas à mão |
| `draw_cuboid_mpl`, `plot_matplotlib`, `plot_segmentation_mpl` | Peças Matplotlib para compor figuras à mão |

`plot_iterations`, `plot_objective` e `browse_iterations` precisam de `result.history`
(não usar `history=False`).

Para diagnosticar um mau resultado, o melhor sinal é `plot_pipeline`. Se uma face não tem
patch, o problema está nas normais ou nos patches; se os patches estão certos e as caixas
iniciais não, está na seleção; se as caixas iniciais estão certas e as finais não, está no
Lloyd ou na contagem de caixas.

### `synthetic.py`

Gera dados de teste com resposta conhecida (usa `cuboid_seg.Cuboid`, a classe Rust):

- `sample_cuboid_surface(cuboid, n_points, rng, faces=None, noise_sigma=0)` → (pontos, face
  de cada ponto). Sorteia a face de cada ponto com probabilidade proporcional à área,
  sorteia coordenadas locais uniformes e fixa a coordenada normal em s·hⱼ.
- `place_on_face(base, face, half_extents, spin_deg=0, offset=(0, 0))` → `Cuboid`: uma
  caixa nova encostada a uma face de outra, rodada em torno da normal dessa face e deslocada
  ao longo dela.
- `touching_boxes_cloud(cuboids, rng, density=40000, noise_sigma=0.002,
  outlier_fraction=0.01, floor_z=0.0)` → (pontos, etiqueta verdadeira). Simula uma
  digitalização multi-vista: amostra todas as faces e remove os pontos que nenhuma câmara
  veria — dentro ou em cima de outra caixa (faces de contacto) e no plano do chão. Depois
  junta ruído gaussiano e outliers uniformes.
- `random_cluster(rng, n_boxes)` → lista de `Cuboid`: um aglomerado aleatório de caixas
  encostadas (arestas de 12 a 50 cm), uma no chão e as outras encostadas aos lados ou
  empilhadas, sem se interpenetrarem. É o gerador usado pelo relatório de benchmark e pelas
  experiências.

### `metrics.py`

- `label_accuracy(true, pred)`: fração de pontos de caixas na caixa certa, depois de
  emparelhar caixas verdadeiras e encontradas pelo algoritmo húngaro
  (`linear_sum_assignment`), porque a numeração das caixas é arbitrária.
- `label_agreement(a, b)`: fração de todos os pontos (outliers incluídos) com a mesma
  etiqueta em duas segmentações; compara Rust e Python.
- `match_boxes`, `box_errors`, `compare_boxes`: emparelham caixas pelo centro e medem o erro
  do centro, das arestas (depois de alinhar os eixos) e da rotação, módulo as 24 simetrias.

---

## 19. Testes

### Rust: `cargo test --release`

Testes unitários dentro dos próprios ficheiros (`#[cfg(test)]`): validação da `Cuboid`,
cantos sem *underflow*, distância às faces finitas = |distância com sinal|,
`rotation_from_rotvec` = nalgebra, percentis iguais ao NumPy, retângulo de área mínima,
solver de mínimos quadrados (Rosenbrock), 24 simetrias.

### Python: `python -m pytest -q`

| Opção | Efeito |
|---|---|
| `--threads N` | Threads Rust para a sessão inteira (0 = todos os núcleos). Também `CUBOID_SEG_THREADS=N` |
| `--backend rust \| python \| both` | Que implementação testar (por omissão, as duas) |

O cabeçalho do pytest mostra a configuração, por exemplo
`cuboid_seg 0.2.0: Rust threads = 4 (of 8 cores), backend = both`.

`tests/test_cuboid_seg.py` tem os 8 testes originais, corridos **para as duas
implementações** (a fixture `impl` é o pacote `cuboid_seg` ou `cuboid_seg.pure_python`, que
têm as mesmas funções):

| Teste | O que garante |
|---|---|
| `test_rejects_invalid_boxes` | Reflexões e dimensões nulas dão erro |
| `test_finite_face_distance_matches_box_sdf` | min das 6 faces = \|distância com sinal\| |
| `test_finite_face_distance_matches_brute_force` | A fórmula coincide com uma grelha densa em cada face |
| `test_assignment_of_touching_boxes` | Com as caixas verdadeiras, > 99% dos pontos vão para a caixa certa |
| `test_optimizer_recovers_a_box` | Partindo de uma caixa perturbada, o ajuste recupera-a a menos de 3 mm |
| `test_single_box` | Uma caixa: encontra 1, com dimensões a menos de 5 mm |
| `test_three_touching_boxes` | Três caixas encostadas: encontra 3, > 98% dos pontos certos |
| `test_units_do_not_matter` | Os mesmos dados em m e em mm dão o mesmo resultado |

`tests/test_rust.py` tem 12 testes da biblioteca Rust e dos bindings:

| Teste | O que garante |
|---|---|
| `test_rust_matches_python` | Mesmo n.º de caixas, J igual a 0,1%, > 99% de etiquetas iguais, caixas iguais a 1 mm |
| `test_backend_argument` | `backend="python"` usa a sub-biblioteca; um backend desconhecido dá erro |
| `test_same_costs_as_python` | `point_costs` e `assign_points` iguais aos do Python |
| `test_lloyd_from_true_boxes` | `generalized_lloyd` a partir das caixas verdadeiras |
| `test_session_threads_are_used` | O `--threads` da sessão chega às chamadas |
| `test_threads_do_not_change_the_result` | 1, 2 e N threads dão exatamente o mesmo resultado |
| `test_set_num_threads_roundtrip` | `set_num_threads` / `get_num_threads` |
| `test_default_params_match_python` | Os valores por omissão do Rust e do dataclass coincidem |
| `test_given_scales_are_used` | `spacing` e `sigma` dados são respeitados |
| `test_cuboid_object_protocol` | Pickle, cópia, atributos, validação, métodos iguais aos do Python |
| `test_result_is_consistent` | Formas e tipos do resultado |
| `test_errors` | Entradas inválidas dão `ValueError` |

São 28 testes ao todo (16 + 12), cerca de 25 s em 2 núcleos.

---

## 20. Ferramentas

- **`tools/report.py`**: relatório HTML de erros e benchmark. Corre o pytest (com
  `--threads`), gera ~20 cenas sintéticas (as dos testes, variantes de ruído, outliers,
  unidades e densidade, e 12 aglomerados aleatórios de 1–4 caixas) e segmenta cada uma com
  o Python puro e com o Rust em cada número de threads pedido
  (`python tools/report.py --threads 1,2,4`). Mostra testes falhados, exceções, cenas fora
  dos limiares, exatidão e erros de caixa, concordância Rust ↔ Python, tempos por cena e
  por etapa, aceleração e tempo vs n.º de pontos. Grava também `results.json` e
  `results.csv`, e sai com código 1 se houver algum problema.
- **`tools/experiments.py`**: reproduz a tabela de resultados do Relatório (16 aglomerados
  × 6 condições) e escreve-a em Markdown.
- **Linha de comandos** (`cargo run --release -- pontos.npy --params p.json --out r.json
  --threads 4`): lê `.npy` (float64/float32) ou texto `x y z`, escreve o resultado em JSON.
  Útil para usar a biblioteca fora do Python.

---

## 21. Exercícios para explorar o código

A melhor forma de perceber o código é mexer nele. Por ordem de dificuldade:

1. **Uma caixa à mão.** Crie uma `Cuboid`, gere pontos com `sample_cuboid_surface` e
   confirme que `face_sq_distances` dá ≈ 0 na face de onde cada ponto veio. Depois afaste
   um ponto além de uma aresta e compare com a distância ao plano infinito. Faça o mesmo
   com `cuboid_seg.pure_python.Cuboid` e compare os números.
2. **Só a atribuição.** Com as caixas verdadeiras do exemplo, chame `assign_points`
   diretamente. Conte quantos pontos mudam de caixa quando `normal_weight` passa de 4 para
   0. Onde ficam esses pontos?
3. **O efeito de β.** Corra o exemplo com `box_penalty` = 1837 (o valor por omissão), 5000 e
   12250. Use `plot_pipeline` para ver onde aparecem caixas a mais.
4. **Seguir o Lloyd.** Percorra `result.history`, imprima `stage`, `iteration`,
   `objective` e `sigma_used`, e veja o annealing nos valores de σ. Use `plot_iterations`
   para ver as caixas a mover-se.
5. **Threads.** Corra o exemplo com `threads` = 1, 2, 4, … e compare `result.timings`. Que
   etapas ganham mais com as threads? Porque é que o ganho total fica abaixo do número de
   threads? (Pista: secção 17.)
6. **Rust contra Python.** Com `tools/report.py --quick`, veja em que etapa o Rust ganha
   mais ao Python (os patches) e em qual ganha menos (o Lloyd). Porquê?
7. **Ruído.** Faça variar `noise_sigma` em `touching_boxes_cloud` (1, 2, 5, 10 mm) e compare
   o `result.sigma` estimado com o verdadeiro. Porque é que fica ligeiramente abaixo?
8. **Partir uma caixa.** Construa uma caixa tapada ao meio por outra (use `place_on_face`) e
   procure no `result.log` a linha "merged boxes".
9. **Jacobiano analítico (projeto, Rust).** Substitua as diferenças finitas de
   `least_squares.rs` pelo Jacobiano analítico dos resíduos de `optimization.rs` e meça o
   ganho no Lloyd.
10. **Atribuição suave (projeto).** Substitua o mínimo em `assign_points` e `objective` por
    uma mistura −log Σₖ exp(−Eₖ/2) e veja se as caixas fantasma desaparecem com o β por
    omissão (Relatório, secção 13).
