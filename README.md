# Trabalho 1 - Sistemas Avançados de Visão Industrial

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Rust 1.89+](https://img.shields.io/badge/Rust-1.89+-orange.svg)](https://www.rust-lang.org/tools/install)

> **Aviso Legal Relativo a Projetos Académicos**
>
> Este repositório contém todos os documentos relativos ao **SAVIBoxes**, desenvolvido como primeiro trabalho prático da cadeira de SAVI (Sistemas Avançados de Visão Industrial, Universidade de Aveiro, ano letivo 2026/2027).
>
> Na implementação deste trabalho **não foram utilizados dados reais**: todos os dados provêm de um simulador. Para utilizar imagens reais, seria necessário ajustar alguns parâmetros, devido ao maior ruído dos sensores.

## Sobre o projeto

Primeiro trabalho da UC de Sistemas Avançados de Visão Industrial. O objetivo é fundir (registar) um conjunto de nuvens de pontos obtidas num simulador e identificar as caixas que se encontram em cima da mesa, tanto pela sua geometria como pela sua cor.

O programa lê todas as nuvens de pontos de uma cena (uma por câmara; as cenas de exemplo têm 8, mas o número pode variar), funde-as numa única nuvem no referencial da câmara 0, deteta as caixas e escreve as poses das câmaras e das caixas no ficheiro `result.json`.

## Índice

- [Instalação](#instalação)
- [Utilização](#utilização)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Níveis de dificuldade](#níveis-de-dificuldade)
- [Método](#método)
- [Limitações e trabalho futuro](#limitações-e-trabalho-futuro)
- [Autores](#autores)
- [Notas de Desenvolvimento e Transparência](#notas-de-desenvolvimento-e-transparência)
- [Licença](#licença)

## Instalação

### Pré-requisitos

- **Rust e Cargo (≥ 1.89):** necessários para compilar a biblioteca `cuboid_seg` (PyO3 + [maturin](https://www.maturin.rs/)).
- **[uv](https://docs.astral.sh/uv/):** gestor de ambientes e dependências Python (instala automaticamente o **Python ≥ 3.12** se ainda não estiver instalado no sistema).
- **(Apenas Windows) Microsoft C++ Build Tools:** necessários para o linker do Rust (`link.exe`); podem ser instalados através do [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) selecionando a carga de trabalho "Desktop development with C++".

### 1. Instalar o Rust, o Cargo (rustup) e o linker C/C++

O compilador Rust precisa de um linker nativo do sistema.

**macOS:**

Instala primeiro as Command Line Tools da Apple (inclui o linker `clang`) e depois o rustup:

```bash
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

**Linux (Ubuntu/Debian):**

Instala o `build-essential` (inclui `gcc` e o linker `ld`) e depois o rustup:

```bash
sudo apt update && sudo apt install -y build-essential
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

(Após instalar o rustup no Linux ou macOS, reinicia o terminal ou corre `source "$HOME/.cargo/env"` para atualizar o PATH.)

**Windows:**

Descarrega e executa o instalador oficial `rustup-init.exe` a partir de [rust-lang.org/install.html](https://rust-lang.org/install.html). Durante a instalação, o assistente pergunta se pretendes instalar os **Microsoft C++ Build Tools** (necessários para o linker `link.exe`) — aceita essa opção (ou instala manualmente o [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) com a carga de trabalho "Desktop development with C++").

Verifica que o compilador e o gestor de pacotes estão disponíveis:

```bash
rustc --version
cargo --version
```

Para outros sistemas operativos ou resolução de problemas, consulta a [documentação oficial do Rust](https://rust-lang.github.io/rustup/installation/index.html).

### 2. Instalar o uv

**Linux e macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Reinicia o terminal e confirma a instalação:

```bash
uv --version
```

Para outros métodos de instalação (Homebrew, WinGet, Cargo, etc.), consulta a [documentação oficial do uv](https://docs.astral.sh/uv/getting-started/installation/).

## Utilização

### Preparar o ambiente

Na pasta do repositório, o `uv` cria o ambiente virtual, instala as dependências Python e compila a biblioteca Rust `cuboid_seg` (a primeira vez demora alguns minutos):

```bash
uv sync
```

Para confirmar que tudo ficou bem instalado, podem correr-se os testes da `cuboid_seg`:

```bash
uv run pytest
```

### Colocar as cenas

As cenas não fazem parte do repositório. Cada cena é uma pasta dentro de `scenes/` com a subpasta `point_clouds`:

```
scenes/
  cena_1/
    point_clouds/000.ply, 001.ply, ...   # câmara i = i-ésimo ficheiro por ordem do nome
    ground_truth.json                    # opcional, só para avaliar
```

As cenas podem ser geradas com o [simulador](https://github.com/miguelriemoliveira/SAVI_26-27/tree/main/Trabalho1/simulator) do docente. Só são usadas as nuvens de pontos: o `ground_truth.json` nunca entra no algoritmo e serve apenas para calcular os erros.

### Correr o programa

```bash
uv run main.py                              # menu para escolher uma cena (ou todas)
uv run main.py --scene scenes/cena_1        # uma cena em concreto
uv run main.py --all --save-plots           # todas as cenas, com as figuras gravadas
uv run main.py --scene scenes/cena_1 --gt -v   # compara com o ground truth e mostra o detalhe
```

| Opção | Descrição |
|---|---|
| `--scene PASTA` | Cena a processar. Sem esta opção (e sem `--all`) aparece um menu. |
| `--all` | Processa todas as cenas de `--scenes-dir`. |
| `--scenes-dir PASTA` | Pasta com as cenas (por omissão `scenes/`). |
| `-o`, `--output PASTA` | Pasta de saída (por omissão `out/`). |
| `--gt` | Compara as caixas e as poses das câmaras com o `ground_truth.json`. |
| `-v`, `--verbose` | Mostra as mensagens do algoritmo, o IoU de cada caixa e o erro de cada câmara. |
| `--save-plots` | Grava as figuras em `<output>/<cena>/fig_N.png`. |
| `--plot` | Mostra as figuras no fim (só com uma cena). |
| `--show-3d` | Abre as janelas 3D do Open3D (só com uma cena). |

### Resultados

Para cada cena é escrito `<output>/<cena>/result.json`, no mesmo formato do *ground truth* e no referencial da câmara 0:

```json
{
  "cameras": [{"image": "000", "T_camera0_camera": [[...], [...], [...], [...]]}, ...],
  "boxes":   [{"T_camera0_box": [[...], ...], "length": 0.14, "width": 0.14, "height": 0.30}, ...]
}
```

Com `--gt`, a tabela final mostra:

- **IoU médio das caixas:** cada caixa prevista é emparelhada com uma caixa do *ground truth* pelo algoritmo húngaro e é calculada a interseção sobre a união dos dois volumes orientados. Caixas a mais ou a menos contam com IoU = 0.
- **Erro das câmaras:** diferença de rotação (graus) e de translação (cm) de cada câmara em relação à câmara 0.

A pasta [`out/`](out) contém os resultados obtidos nas cinco cenas do dia da apresentação.

## Estrutura do repositório

| Ficheiro / pasta | Conteúdo |
|---|---|
| `main.py` | Linha de comandos: escolhe as cenas, corre o algoritmo, escreve os resultados e as métricas. |
| `cloud_union.py` | União das nuvens: registo, grafo de poses, correção da cor e extração das caixas de cada vista. |
| `box_extraction.py` | Separação por cor e ajuste dos cuboides a cada grupo de cor. |
| `metrics.py` | IoU entre caixas orientadas e erro das poses das câmaras. |
| `scene_io.py` | Leitura das cenas e escrita do `result.json`. |
| `cuboid_seg/` | Biblioteca de segmentação em cuboides (Rust + Python), com [README](cuboid_seg/README.md) próprio. |
| `imagens/` | Imagens usadas neste README. |
| `out/` | Resultados das cenas da apresentação. |

## Níveis de dificuldade

O trabalho está organizado em 4 níveis de dificuldade crescente, que vão de uma única caixa isolada até várias caixas em contacto e de cores diferentes.

<table>
  <tr>
    <td align="center">
      <b>Nível 1: uma caixa</b><br>
      <img src="imagens/nivel1.png" alt="Nível 1: uma caixa" width="400">
    </td>
    <td align="center">
      <b>Nível 2: várias caixas separadas, da mesma cor</b><br>
      <img src="imagens/nivel2.png" alt="Nível 2: várias caixas separadas, da mesma cor" width="400">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>Nível 3: várias caixas em contacto, da mesma cor</b><br>
      <img src="imagens/nivel3.png" alt="Nível 3: várias caixas em contacto, da mesma cor" width="400">
    </td>
    <td align="center">
      <b>Nível 4: várias caixas em contacto, de cores diferentes</b><br>
      <img src="imagens/nivel4.png" alt="Nível 4: várias caixas em contacto, de cores diferentes" width="400">
    </td>
  </tr>
</table>

Estas cenas foram obtidas através do [simulador](https://github.com/miguelriemoliveira/SAVI_26-27/tree/main/Trabalho1/simulator) fornecido pelo docente.

### Cenas adicionais

Para além dos 4 níveis, foram testadas duas cenas extra para aumentar a robustez do programa.

**Mesa vazia.** Esta cena permite verificar o comportamento perante uma superfície plana e sem características distintivas. Como o tampo liso não restringe o alinhamento, o registo das nuvens fica mal condicionado. A cena serve também para confirmar que o programa não deteta caixas inexistentes.

![Mesa vazia](imagens/mesa_vazia.png)

**Mesa cheia de caixas.** Nesta cena as caixas são muitas e estão muito próximas, tapando grande parte da mesa. Permite avaliar se o programa ainda consegue fundir as nuvens, separar e detetar todas as caixas e manter baixos os erros de pose e de dimensões em relação ao *ground truth*.

![Mesa cheia de caixas](imagens/caixas_muitas.png)

## Método

O programa tem duas partes:

- **União das nuvens** (`cloud_union.py`): produz uma única nuvem só com as caixas, no referencial da câmara 0 e com a cor corrigida.
- **Deteção das caixas** (`box_extraction.py` + `cuboid_seg`): separa essa nuvem em caixas e estima a pose e as dimensões de cada uma.

```mermaid
flowchart TD
    A["n nuvens de pontos<br/>(referencial de cada câmara)"] --> B["1. Preparar cada nuvem<br/>chão, referencial de gravidade, FPFH,<br/>brilho e contraste"]
    B --> C["2. Otimizar brilho e contraste<br/>cor' = s·cor + b por vista"]
    C --> D["3. Registar pares de vistas<br/>RANSAC 4 DOF + GICP + ICP"]
    D --> E["4. Grafo de poses<br/>câmara 0 fixa"]
    E --> F["5. Extrair as caixas de cada vista,<br/>corrigir a cor e unir no referencial da câmara 0"]
    F --> G["6. Separar por cor<br/>Lab + HDBSCAN"]
    G --> H["7. Ajustar cuboides<br/>Lloyd generalizado (cuboid_seg)"]
    H --> I["result.json<br/>poses das câmaras e das caixas"]
```

Os passos 1, 3 e 5 tratam cada vista (ou cada par de vistas) de forma independente, por isso correm em paralelo com `multiprocessing`.

### União das nuvens de pontos

**Preparação.** Cada nuvem é reduzida com *voxel downsampling* (1 cm para o ICP, 3 cm para os descritores) e limpa de *outliers* estatísticos. O chão é encontrado por RANSAC de planos: é o maior plano com a normal a apontar para cima e com mais de 10% dos pontos; se o maior plano for uma parede, é retirado e a procura repete-se. Com o chão define-se um **referencial de gravidade** (z vertical, chão em z = 0). Neste referencial, duas vistas só diferem por uma rotação em torno de z e uma translação, o que reduz o registo de 6 para **4 graus de liberdade**. Para o registo ficam apenas os pontos a mais de 3 cm do chão (e, no ICP fino, a menos de 3 m da câmara); destes são calculadas as normais e os descritores FPFH.

**Registo de cada par.** Com *n* câmaras, registam-se os *n* − 1 pares de vistas vizinhas (0–1, 1–2, …) e o par que fecha o ciclo (0 – *n*−1). Cada par é registado do grosseiro para o fino:

1. correspondências entre descritores FPFH, mútuas ou que passem o *ratio test*;
2. **RANSAC de 4 graus de liberdade**: cada hipótese usa apenas 2 correspondências; os pares que não conservam as distâncias horizontais e as alturas são descartados antes de contar os *inliers*; ficam as 5 melhores hipóteses distintas, para não cair em soluções simétricas;
3. cada hipótese é refinada com **Generalized ICP** nas nuvens grosseiras (6 → 4 cm); as hipóteses que convergem para a mesma solução contam uma só vez;
4. as candidatas com *fitness* de pelo menos 60% da melhor são refinadas com **ICP ponto-a-plano** multi-escala (4 → 0,75 cm) com o *kernel* robusto de **Tukey**;
5. fica a solução com maior *fitness*.

**Grafo de poses.** Os pares com *fitness* suficiente (≥ 0,23) formam um grafo; se alguma vista ficar isolada, é recuperado o melhor par descartado que a liga. As poses iniciais vêm de uma árvore de máximo *fitness* (Prim) e são otimizadas globalmente (Levenberg–Marquardt, Open3D), com a câmara 0 fixa na identidade. O resultado são as matrizes `T_camera0_camera` de cada câmara.

O registo usa apenas a geometria. Foi experimentado o *Colored ICP*, mas este aumentou o erro das poses de 0,14 cm para cerca de 0,44 cm: as faces das caixas têm cor quase uniforme e, mesmo depois da correção, ainda há pequenas diferenças de cor entre vistas.

### Correção de brilho e contraste

O simulador altera a exposição de cada imagem, por isso a mesma superfície aparece mais clara numa vista e mais escura noutra. Quando as nuvens são unidas, os pontos de vistas diferentes misturam-se e cada face fica com manchas de tons diferentes. Isto prejudica sobretudo a separação por cor: uma caixa pode ser dividida em duas classes, ou duas caixas de cores parecidas podem ser juntas.

<p align="center">
  <img src="imagens/exposure.jpeg" alt="Nuvem das caixas antes (em cima) e depois (em baixo) da correção de brilho e contraste" width="500">
</p>
<p align="center"><i>Nuvem unida das caixas antes (em cima) e depois (em baixo) da correção de brilho e contraste.</i></p>

Na imagem de cima, as faces laterais aparecem escurecidas e há pontos com tons diferentes misturados na mesma face. Na de baixo, cada caixa tem uma cor mais uniforme.

**O modelo.** Cada vista *i* recebe um ganho *sᵢ* e um desvio *bᵢ*, aplicados por igual aos três canais RGB (valores entre 0 e 1):

> cor' = *sᵢ* · cor + *bᵢ*, limitada ao intervalo [0, 1]

Para cada vista mede-se o **brilho** *μᵢ* (média de todos os valores R, G e B da nuvem) e o **contraste** *σᵢ* (desvio padrão desses valores). Com a transformação acima, o brilho passa a *sᵢ μᵢ + bᵢ* e o contraste a |*sᵢ*| *σᵢ*.

**A otimização.** Os 2*n* parâmetros (*s*₀ … *s*ₙ₋₁, *b*₀ … *b*ₙ₋₁) minimizam a soma de três termos:

> J(s, b) = Σᵢ ( μ̄ − (sᵢ μᵢ + bᵢ) )²  +  w · Σᵢ ( |sᵢ| σᵢ − σ̄' )²  +  λ · Σᵢ [ (sᵢ − 1)² + bᵢ² ]

- o primeiro termo leva o brilho de cada vista até ao brilho médio de todas, μ̄;
- o segundo iguala os contrastes corrigidos entre si (σ̄' é a média dos |*sⱼ*| *σⱼ*), com peso *w* = 1;
- o terceiro é uma **regularização *ridge*** (λ = 0,01). Sem ela, o problema tem infinitas soluções, porque qualquer nível de contraste comum satisfaz o segundo termo e o desvio *b* compensa sempre o brilho. A regularização escolhe, entre essas soluções, a que menos altera as cores originais (perto de *s* = 1 e *b* = 0).

A minimização é feita com o `scipy.optimize.minimize` (método **L-BFGS-B**), a partir de *s* = 1 e *b* = 0. O problema é pequeno (16 variáveis para 8 vistas) e resolve-se em milissegundos.

Os valores de *s* e *b* são calculados logo após a preparação (passo 2), mas só são aplicados no passo 5, aos pontos das caixas de cada vista, antes de estas serem unidas. Com `-v`, o programa mostra o brilho e o contraste de cada vista antes e depois da correção.

### Deteção de objetos em cima da mesa

Em cada vista, retira-se o chão (já conhecido do registo). Entre os pontos com normal vertical, o maior plano encontrado por RANSAC é o tampo da mesa. Ficam os pontos a mais de 2 cm acima da mesa e aplica-se **DBSCAN com a mesa como semente**: só o grupo ligado à mesa é mantido, o que elimina paredes e móveis, e os pontos da mesa são retirados.

Como só entram pontos a mais de 2 cm acima da mesa, os lados das caixas perdiam esses 2 cm. Por isso, os pontos dessa faixa que têm **normal horizontal** (lados de caixa, não tampo) e que estão, na horizontal, a menos de 1,5 cm de uma caixa voltam a ser juntos às caixas. Assim, as caixas chegam até à mesa sem trazer a borda do tampo.

As caixas de todas as vistas são transformadas para a câmara 0, com a cor corrigida, e unidas numa única nuvem, que é reamostrada (0,5 cm) e limpa de *outliers*.

### Deteção de clusters (cor e geometria)

**Separação por cor.** A nuvem das caixas é reduzida (2 cm) e as cores passam para o espaço **CIE Lab**. O HDBSCAN agrupa os pontos pelas componentes de cor (a\*, b\*), sem a luminosidade, para que as sombras não separem uma caixa. Os pontos de ruído juntam-se à classe de cor mais próxima. Depois, as classes são fundidas em dois casos:

- **cores perceptualmente parecidas:** distância ΔE2000 < 10 entre as medianas das classes, também calculada sem a luminosidade (L fixo em 50);
- **mesma "crista" no plano a\*b\*:** a mesma cor com sombreados diferentes forma um segmento alongado em a\*b\*; duas classes cujos segmentos são paralelos, alinhados e contíguos são a mesma cor.

As etiquetas voltam à nuvem completa pelo vizinho mais próximo. Grupos com menos de 150 pontos são ignorados.

**Ajuste de cuboides (`cuboid_seg`).** Cada grupo de cor pode ter várias caixas encostadas, por isso é dividido em cuboides por um **algoritmo de Lloyd generalizado**: em vez de centroides (como no k-means), cada grupo é um cuboide e cada ponto é explicado pela face finita mais próxima. O algoritmo:

1. estima a escala e o ruído da nuvem e encontra *patches* planares (*region growing*);
2. propõe caixas a partir de pares e triplos de *patches* perpendiculares e escolhe o subconjunto que melhor explica os pontos (problema de *facility location*);
3. alterna entre atribuir pontos às faces e reajustar cada caixa (9 graus de liberdade, mínimos quadrados robustos);
4. adiciona, funde ou remove caixas enquanto o custo total, com uma penalização por caixa, diminuir.

A penalização por caixa cresce com o número de pontos do grupo, para que nuvens mais densas não sejam partidas em caixas a mais.

A biblioteca é em Rust, paralela (`rayon`), e tem também uma versão em Python puro com a mesma API. Detalhes no [relatório](cuboid_seg/docs/relatorio.md) e no [guia do código](cuboid_seg/docs/guia_do_codigo.md).

## Limitações e trabalho futuro

- **Resultados não determinísticos:** o RANSAC do registo e a inicialização do `cuboid_seg` não usam uma *seed* fixa, por isso duas execuções na mesma cena podem dar resultados ligeiramente diferentes, incluindo, em casos difíceis, um número diferente de caixas.
- **Caixas que se juntam:** em cenas com muitas caixas encostadas e da mesma cor, duas caixas podem ser detetadas como uma só.
- **Correção de cor:** o brilho e o contraste são medidos na nuvem inteira de cada vista, que inclui partes diferentes da sala. Medir apenas na zona comum (mesa e caixas) deverá corrigir melhor a exposição.
- **Grafo de poses:** só se registam vistas vizinhas e o fecho do ciclo. Registar também pares i–i+2 tornaria o grafo mais robusto quando um par falha.

## Autores

- [Pedro Lopes](https://github.com/PedroFigueiredoLopes), n.º 113527
- [Marco Pereira](https://github.com/marcoaparicio1320-png), n.º 130641

**Docente:** Prof. Miguel Riem Oliveira

## Notas de Desenvolvimento e Transparência

Este projeto foi desenvolvido no contexto de uma unidade curricular, com o tempo limitado que isso implica. Para contextualização:

- **Utilização de IA:** foi usada IA durante o desenvolvimento para apoiar a escrita de código, a conversão de algumas partes de Python para Rust e a redação de partes deste README. Todo o código e conteúdo foram revistos e testados pelos autores.

## Licença

Este projeto está licenciado sob a licença MIT. Ver o ficheiro [LICENSE](LICENSE) para mais detalhes.
