# Trabalho 1 - Sistemas Avançados de Visão Industrial

Primeiro trabalho da UC de Sistemas Avançados de Visão Industrial. O objetivo é fundir (registar) um conjunto de nuvens de pontos obtidas num simulador, identificar as caixas que se encontram em cima da mesa e gerar um ficheiro `result.json` com a pose e as dimensões de cada caixa, com erros na ordem dos milímetros.

> Trabalho realizado no âmbito da unidade curricular de **SAVI**,
> do **Mestrado em Engenharia Mecânica**, na **Universidade de Aveiro** (ano letivo 2026/2027).

## Instalação

Este projeto usa o [uv](https://docs.astral.sh/uv/) para gerir as dependências:

```bash
uv sync
```

Em alternativa, com pip:

```bash
pip install -r requirements.txt
```

## Utilização

Primeiro é necessário criar algumas cenas com o auxílio do simulador:

![Simulador](imagens/simulador.png)

Aqui é possível adicionar e transformar várias caixas, criando uma grande variedade de cenas que ajudam a tornar o código mais robusto e a detetar erros.

Com as cenas criadas, basta executar:

```bash
python main.py
```

O resultado é guardado em `result.json`, que contém as dimensões e poses das caixas presentes nas cenas, bem como os erros relativos ao *ground truth*.

## Níveis de dificuldade

O trabalho está organizado em 4 níveis de dificuldade crescente, que vão de uma única caixa isolada até várias caixas em contacto e de cores diferentes.

<table>
  <tr>
    <td align="center">
      <b>Nível 1: uma caixa</b><br>
      <img src="imagens/nivel1.png" width="400">
    </td>
    <td align="center">
      <b>Nível 2: várias caixas separadas, da mesma cor</b><br>
      <img src="imagens/nivel2.png" width="400">
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>Nível 3: várias caixas em contacto, da mesma cor</b><br>
      <img src="imagens/nivel3.png" width="400">
    </td>
    <td align="center">
      <b>Nível 4: várias caixas em contacto, de cores diferentes</b><br>
      <img src="imagens/nivel4.png" width="400">
    </td>
  </tr>
</table>

### Cenas adicionais

Para além dos 4 níveis, foram testadas duas cenas extra para aumentar a robustez do programa.

**Mesa vazia.** Esta cena permite verificar o comportamento perante uma superfície plana e sem características distintivas. Como o tampo liso não restringe o alinhamento, o registo das nuvens fica mal condicionado, e a cena serve também para confirmar que o programa não deteta caixas inexistentes.

![Mesa vazia](imagens/mesa_vazia.png)

**Mesa cheia de caixas.** Nesta cena as caixas são muitas e estão muito próximas, tapando grande parte da mesa. Permite avaliar se o programa ainda consegue fundir as nuvens, separar e detetar todas as caixas e manter erros de pose e dimensões baixos em relação ao *ground truth*.

![Mesa cheia de caixas](imagens/caixas_muitas.png)


## Método

### União das nuvens de pontos

(Explicar como as nuvens foram registadas: algoritmo usado, por exemplo ICP, e porquê.)

### Deteção de objetos em cima da mesa

(Explicar como se separa a mesa dos objetos, por exemplo RANSAC para o plano da mesa.)

### Deteção de clusters (geométricos e cores)

(Explicar como se agrupam os pontos em caixas individuais e como se estimam pose e dimensões.)

## Resultados

## Autores

- [Pedro Lopes](https://github.com/PedroFigueiredoLopes), n.º 113527
- [Marco Pereira](https://github.com/marcoaparicio1320-png), n.º 130641

**Docente:** Prof. Miguel Riem Oliveira

## Licença

Este projeto está licenciado sob a licença MIT. Ver o ficheiro [LICENSE](LICENSE.txt) para mais detalhes.
