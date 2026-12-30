# SAR Focus

Biblioteca em Python para reconstruir imagens de radar de abertura sintética (SAR) por retroprojeção. Para cada ponto de uma grade, a biblioteca calcula a distância óptica até a antena, interpola os ecos e corrige a fase antes da soma. Também informa quantos pulsos contribuíram e qual foi o peso total de cada ponto.

## Como experimentar

Use Python 3.10 ou mais recente. No terminal, dentro da pasta do projeto, execute os comandos abaixo.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[test]"
python -m examples.point
python -m unittest discover -s tests -v
```

A simulação cria 129 pulsos e um único refletor ideal. O pico reconstruído deve aparecer no centro da grade, com deslocamento de 0,00 m nos dois eixos. O comando `python -m examples.profiles` gera os perfis de potência.

![Cortes da resposta simulada em azimute e distância no solo](examples/profiles.svg)

## Como interpretar

- **Soma complexa**. Combina os ecos após a compensação da fase.
- **Potência incoerente**. Mede a média ponderada das potências individuais. Ela pode permanecer alta mesmo quando os sinais se cancelam.
- **Coerência**. Compara a potência da soma coerente com a energia ponderada disponível.
- **Cobertura**. Use `counts` e `weight_sum` para reconhecer pontos sem nenhuma amostra válida.

A entrada exige amostras complexas com compressão em distância. Um arquivo de intensidade sem fase é insuficiente. As posições da antena e da grade devem usar o mesmo sistema cartesiano, em metros. A opção de refração usa uma interface plana e um segundo meio homogêneo.

O pacote inclui apenas casos sintéticos. Os testes verificam o comportamento matemático e computacional nessas condições. A precisão em campo exige uma validação própria com dados observados.

Consulte a [referência da função e os formatos de entrada](README.md#data-contract). Para relatar um problema, inclua um exemplo simulado que reproduza o resultado e a versão do Python.

[Licença MIT](LICENSE).
