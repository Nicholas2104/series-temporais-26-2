# A2 - Diagnóstico, SARIMA e modelos com features escolhidos por backtest

**Séries Temporais - FGV EMAp - 2026/2**

Bryan Santos Monteiro.
João Vitor Tomaz Alves Ferreira.
Nicholas Costa.
Roger Vinícius Pereira Augusto.
Sofia Azeredo de Moura Monteiro.
Vinício Vasconcelos Muniz Deusdará.

O projeto foi refeito a partir do checklist da A2. O relatório está em [`relatorio.ipynb`](relatorio.ipynb); o das Tasks 1 e 2, como foi entregue, está em [`entregas_anteriores/`](entregas_anteriores/).

## Como rodar

```bash
python -m pip install -r requirements.txt && python main.py
```

`main.py` lê as escolhas em [`resultados/escolhas.json`](resultados/escolhas.json), ajusta os modelos escolhidos só no treino e grava `previsoes_validacao.csv` e `metricas.csv` na raiz, além das figuras de diagnóstico em `figuras/`. Leva cerca de 1 minuto.

O pipeline tem dois estágios:

| Comando | O que faz | Tempo |
|---------|-----------|-------|
| `python selecao.py tudo` | escolhe tudo no backtest de 8 origens dentro do treino e grava as tabelas em `resultados/` (estágios `sarima`, `linear`, `arvore`, `rede`, `campeao`, também rodáveis um a um) | várias horas de CPU (a grade da rede domina) |
| `python main.py` | ajusta os vencedores no treino completo e só **publica** a validação | ~1 min |

As tabelas de `resultados/` estão versionadas, então `python main.py` sozinho reproduz `metricas.csv`. Os resultados ficam em cache por linha: se `selecao.py` for interrompido, a próxima execução continua de onde parou.

Testes e conferência da entrega:

```bash
python -m pytest
python checks/check_task1.py --submission .
python checks/check_task2.py --submission .
```

## Dados e split

| Arquivo | Período | Uso |
|---------|---------|-----|
| `dados/treino.csv` | 2011-01-29 a 2016-03-27 | ajuste e backtest (todas as escolhas) |
| `dados/validacao.csv` | 2016-03-28 a 2016-04-24 | só publicação das métricas (28 dias) |
| `dados/holdout_datas.csv` | 2016-04-25 a 2016-05-22 | só datas, fora desta entrega |
| `dados/covariaveis.csv` | 2011-01-29 a 2016-05-22 | SNAP, eventos e preço semanal |

## Como as escolhas são feitas

- **Backtest:** 8 origens a cada 14 dias, de 2015-11-22 a 2016-02-28, cada uma prevendo 28 dias. A última janela termina em 2016-03-27. Em cada origem o modelo é reajustado só com y até a origem. A métrica é o MASE médio nas 8 origens; se a diferença entre o 1º e o 2º for menor que o erro-padrão do 1º, o texto fala em empate.
- **Cada série escolhe sozinha.** Nenhum hiperparâmetro é escolhido pela média das três séries.
- **A validação só publica.** Nenhuma tabela de escolha usa os 28 dias de validação.

## Modelos (vencedores no backtest)

- **Baselines:** `media`, `naive`, `naive_sazonal` (m = 7) e `drift`, em [`src/baselines.py`](src/baselines.py).
- **SARIMA** ([`src/sarima.py`](src/sarima.py)): D = 1 pelo diagnóstico; d = 0 pela regra ADF + KPSS em ∇7 y, declarada antes do AIC. A ordem é escolhida pelo menor AIC numa grade de 144 ordens com d e D fixos, entre ajustes válidos (restrições ligadas, escada de otimizadores, ajustes degenerados descartados). Ordens publicadas: `store_total` (3,0,3)(1,1,1)₇, `FOODS` (2,0,2)(1,1,2)₇, `HOBBIES` (3,0,1)(2,1,1)₇.
- **Linear** ([`src/linear.py`](src/linear.py)): OLS direto e recursivo com 4 conjuntos de colunas, seleção de blocos por stepwise e por best subset (255 subconjuntos), Ridge e Lasso (alpha no backtest, colunas padronizadas) e SARIMAX. Vence o **OLS recursivo com blocos selecionados** nas três séries (em `FOODS` o best subset acha um conjunto melhor que o do stepwise, dentro do erro-padrão).
- **Árvore** ([`src/arvore.py`](src/arvore.py)): DecisionTree, RandomForest e GradientBoosting, incluindo o padrão da biblioteca; varre número de árvores, profundidade e mínimo por folha. Vence o **GradientBoosting** nas três séries: direto em `store_total` e `FOODS`, recursivo em `HOBBIES`.
- **Rede** ([`src/rede.py`](src/rede.py)): MLP e as sequenciais LSTM e GRU na mesma grade; épocas {50, 100, 200}, média de 3 sementes. Vence o **MLP recursivo** nas três séries.

Detalhes e tabelas completas: [`relatorio.ipynb`](relatorio.ipynb) e [`resultados/`](resultados/).

## Resultados

MASE médio no backtest (escolha) e MASE na validação (publicação). O campeão de cada série vem do backtest.

| Série | Naive sazonal | SARIMA | Linear | Árvore | Rede | Campeão (backtest) |
|-------|---------------|--------|--------|--------|------|---------------------|
| `store_total` backtest | 1,029 | 0,962 | 0,734 | 0,617 | **0,593** | rede (empate com a árvore) |
| `store_total` validação | 1,056 | 0,724 | 0,551 | 0,480 | 0,515 | |
| `FOODS` backtest | 0,981 | 0,878 | 0,704 | 0,681 | **0,547** | rede |
| `FOODS` validação | 1,005 | 0,540 | 0,458 | 0,472 | 0,590 | |
| `HOBBIES` backtest | 0,917 | 0,769 | **0,699** | 0,701 | 0,712 | linear (empate com árvore e rede) |
| `HOBBIES` validação | 1,120 | 0,828 | 0,904 | 0,917 | 0,934 | |

- **Contra o naive sazonal:** nenhum modelo perde, em nenhuma série e em nenhuma métrica.
- **Contra o SARIMA, na validação:**
  - em `FOODS`, a rede perde para o SARIMA nas três métricas;
  - em `HOBBIES`, linear, árvore e rede perdem para o SARIMA nas três métricas.
- **A ordem dos modelos na validação difere da do backtest**, e isso não troca a escolha (relatório, seção 5).
- Valores completos em [`metricas.csv`](metricas.csv).

## Estrutura

```
selecao.py           # estágio 1: escolhas no backtest -> resultados/
main.py              # estágio 2: ajusta os vencedores e publica a validação
relatorio.ipynb      # relatório
src/
  config.py          # período, horizonte, origens, sementes
  dados.py           # leitura do split e das covariáveis
  backtest.py        # backtest multi-origem, cache, resumo, vencedor e empate
  features.py        # blocos de colunas; previsão direta e recursiva
  diagnostico.py     # ACF, PACF e figuras de diagnóstico e resíduos
  baselines.py       # média, naive, naive sazonal, drift
  sarima.py          # regra do d, grade por AIC, validade dos ajustes, Ljung-Box
  linear.py          # OLS, stepwise, best subset, Ridge, Lasso, SARIMAX
  arvore.py          # DecisionTree, RandomForest, GradientBoosting
  rede.py            # MLP, LSTM, GRU
  campeao.py         # vencedor de cada classe e campeão por série
  figuras.py         # tabelas e figuras do relatório
  metricas.py        # MAE, RMSE, MASE
tests/               # pytest (vazamento, regras de escolha, formatos)
resultados/          # tabelas do backtest e escolhas (versionadas)
figuras/             # figuras de diagnóstico, diferenciação e resíduos
entregas_anteriores/ # relatório das Tasks 1 e 2, como entregue
checks/              # scripts públicos de correção
AI_USAGE.md          # uso de IA generativa
```
