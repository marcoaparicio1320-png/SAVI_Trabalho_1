# cuboid_seg

Segmentação de nuvens de pontos de caixas (encostadas, com qualquer rotação) em cuboides,
por um algoritmo de Lloyd generalizado.

- **Biblioteca principal em Rust**, usada a partir do Python através de **PyO3** e
  compilada com **maturin** (`import cuboid_seg`). Também se usa diretamente em Rust ou pela
  linha de comandos.
- **Sub-biblioteca `cuboid_seg.pure_python`**: o mesmo algoritmo em Python puro
  (NumPy/SciPy), com a mesma API. É opcional: referência legível, base de comparação, e
  funciona sem Rust.
- Em Python, e a servir às duas: parâmetros, tipos de resultado, dados sintéticos,
  visualização, métricas, testes, relatório de erros e benchmark.

Documentação: [Relatório](docs/relatorio.md) (o algoritmo e os resultados) e
[Guia do código](docs/guia_do_codigo.md) (ficheiro a ficheiro, Rust e Python).

## Instalar

Precisa de [Rust](https://rustup.rs) ≥ 1.89 e Python ≥ 3.9.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install maturin
maturin develop --release              # compila o Rust e instala cuboid_seg (editável)
pip install matplotlib pytest          # visualização e testes
```

Alternativas: `pip install .` (constrói e instala uma wheel) ou `maturin build --release`
(gera a wheel em `target/wheels/` para instalar noutra máquina, sem Rust). Sem `--release`
o Rust fica 10–30× mais lento.

Sem Rust, `import cuboid_seg` continua a funcionar com um aviso, e a sub-biblioteca
`cuboid_seg.pure_python` faz tudo.

## Usar

```python
from cuboid_seg import SegmentationParams, segment_cuboids

params = SegmentationParams(box_penalty=12.25 * 1000)  # nuvens multi-vista densas
result = segment_cuboids(points, params)  # points: (N, 3), qualquer unidade

result.cuboids  # uma Cuboid por caixa: center, rotation, half_extents, dimensions
result.labels  # (N,) caixa de cada ponto, -1 = outlier
result.timings  # segundos por etapa; result.threads = threads usadas

segment_cuboids(points, params, threads=4)  # Rust com 4 threads
segment_cuboids(points, params, backend="python")  # a sub-biblioteca Python
```

```python
from cuboid_seg import pure_python as pp  # a sub-biblioteca, diretamente

result = pp.segment_cuboids(points, params)
```

Também estão disponíveis, nos dois: `Cuboid`, `assign_points`, `point_costs`,
`face_costs`, `optimize_cuboid`, `generalized_lloyd`, `objective`.

### Threads

| Como | Alcance |
|---|---|
| `segment_cuboids(..., threads=4)` (e nas outras funções) | Esta chamada |
| `cuboid_seg.set_num_threads(4)` | O resto do processo (0 = todos os núcleos) |
| `CUBOID_SEG_THREADS=4` | Variável de ambiente, lida ao importar |
| `pytest --threads 4` | A sessão de testes inteira |
| `cuboid_seg pontos.npy --threads 4` | A linha de comandos |

Por omissão usa todos os núcleos. O resultado é o mesmo com qualquer número de threads.

### Exemplo e visualização

```bash
python examples/example.py                     # três caixas encostadas; grava 3 figuras PNG
python examples/example.py --threads 1
python examples/example.py --backend python
```

`cuboid_seg.visualization` tem `plot_pipeline`, `visualize_segmentation`,
`plot_iterations`, `plot_objective` (Matplotlib) e `browse_iterations`, `show_open3d`
(Open3D, opcional: `pip install open3d`).

### Rust e linha de comandos

```rust
use cuboid_seg::pipeline::{segment_cuboids, SegmentationParams};
let result = segment_cuboids(&points, &SegmentationParams::default());
```

```bash
cargo run --release -- pontos.npy --params params.json --out resultado.json --threads 4
#   pontos: .npy (N,3) float64/float32, ou texto "x y z" (.xyz/.csv/.txt)
#   params.json: só os campos a mudar, ex. {"box_penalty": 12250}
```

## Testes

```bash
python -m pytest -q                      # 28 testes: os 8 originais nas duas implementações + 12 do Rust
python -m pytest -q --threads 1          # Rust com 1 thread
python -m pytest -q --backend rust       # só o Rust (rust | python | both)
cargo test --release                     # testes unitários do Rust
```

## Relatório de erros e benchmark

```bash
python tools/report.py                   # -> report/report.html (+ results.json, results.csv)
python tools/report.py --threads 1,2,4   # Rust com 1, 2 e 4 threads
python tools/report.py --quick           # versão curta (4 cenas)
python tools/experiments.py              # a tabela de resultados do Relatório (secção 12)
```

O relatório corre o pytest e ~20 cenas sintéticas, e mostra: testes falhados, exceções e cenas
fora dos limiares; exatidão e erros das caixas face à verdade; concordância Rust ↔ Python;
tempos por cena e por etapa, aceleração, e tempo vs número de pontos. Sai com código 1 se
houver algum problema.

## Estrutura

```
Cargo.toml, pyproject.toml   crate Rust (lib + cdylib) / pacote Python (maturin)
src/                         biblioteca Rust; python.rs = bindings PyO3 (feature "python")
python/cuboid_seg/           API Python, partes partilhadas, synthetic, visualization, metrics
python/cuboid_seg/pure_python/  a sub-biblioteca Python puro
tests/                       pytest (conftest.py: --threads, --backend)
examples/  tools/  docs/     exemplo, relatório/experiências, Relatório e Guia
```
