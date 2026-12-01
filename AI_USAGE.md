# Uso de Inteligência Artificial Generativa

Ferramentas Utilizadas: OpenAI ChatGPT (GPT-4o), Anthropic Claude 3.5 Sonnet, Google Gemini 1.5 Pro  

---
O uso de ferramentas de IA Generativa neste projeto limitou-se ao suporte de programação (debugging, otimização de funções vetorizadas), estruturação de relatórios e documentação, e brainstorming estatístico para diagnóstico de resíduos. Nenhuma decisão analítica, interpretação de parâmetros ou aprovação final de código foi realizada de forma autônoma pelas ferramentas de IA sem a devida validação técnica e execução local pelos integrantes do grupo.

---

## Registro de Interações

### Interpretação de ACF e PACF

Usamos a ferramenta para revisar como padrões observados nesses gráficos poderiam orientar a escolha inicial das ordens de um modelo ARIMA/SARIMA, especialmente considerando a sazonalidade semanal de período 7.

### Revisão da implementação do MASE

Pedimos ajuda para conferir se a escala usada no denominador correspondia ao erro in-sample do naive sazonal semanal calculado apenas sobre o conjunto de treino.

### Debugging pontual

Em alguns momentos, enviamos pequenos trechos de código e mensagens de erro para identificar problemas de índices, dimensões de arrays/dataframes e alinhamento entre datas observadas e previsões.

### Revisão do split temporal

Usamos a IA para conferir a lógica de separação entre treino e validação e verificar se algum trecho poderia introduzir vazamento de informação.

### Comentários e documentação

As ferramentas foram usadas para sugerir formas mais claras de comentar algumas funções e explicar etapas do pipeline no notebook/README.

## Prompts representativos

#### "estou analisando uma série temporal diária de vendas com sazonalidade semanal. na ACF aparecem picos fortes nos lags 7, 14 e 21. como isso pode orientar a escolha inicial dos termos sazonais de um SARIMA? não escreva o código completo; explique apenas como interpretar os gráficos."

#### "para calcular MASE com sazonalidade 7, estou usando no denominador o MAE entre y[t] e y[t-7] somente no conjunto de treino. depois divido o MAE da previsão na validação por esse valor. essa implementação corresponde à definição de MASE sazonal? há algum risco de leakage nessa lógica?"

#### "esse trecho tá retornando previsões com 29 linhas enquanto minha validação tem 28 dias. pode me ajudar a identificar o possível erro de índice ou intervalo? não reescreva o script inteiro; indique onde está o problema e como corrigir."

## Erros da IA que o grupo corrigiu

### Cálculo incorreto da escala do MASE

Em uma das respostas, a IA sugeriu calcular o denominador do MASE usando diferenças consecutivas (y[t] - y[t-1]), que seria adequado para uma escala baseada em naive não sazonal. Como as séries desta tarefa têm sazonalidade semanal e o enunciado determina período 7, corrigimos o cálculo para usar os erros in-sample do naive sazonal:
|y[t] - y[t-7]|
calculados exclusivamente no conjunto de treino.

### Sugestão de refazer o modelo após observar a validação

Ao discutir um resultado ruim do SARIMA, a IA sugeriu testar novas especificações usando diretamente o desempenho nos 28 dias de validação como critério repetido de escolha. Consideramos que isso poderia levar a um ajuste excessivo à validação. Em vez disso, mantivemos a identificação baseada no treino, nos diagnósticos da série e em critérios de ajuste apropriados, usando a validação principalmente para a comparação final entre os modelos.

### Desalinhamento de datas no debugging

Em uma sugestão de correção de código, a IA propôs construir o intervalo de previsão incluindo também o último dia do treino, o que gerava uma previsão a mais e deslocava o alinhamento com a validação. O grupo identificou o problema ao conferir o número de linhas e as datas esperadas e corrigiu o intervalo para conter exatamente os 28 dias de 2016-03-28 a 2016-04-24.


## Responsabilidade

A responsabilidade pelas decisões metodológicas, pela validação dos resultados
e pela versão final do código permaneceu integralmente com os integrantes do
grupo. As respostas geradas pelas ferramentas de IA foram revisadas e testadas
antes de qualquer incorporação ao projeto.


---

# Task 2 — Features e três classes

## Ferramentas usadas

As mesmas da Task 1 (ChatGPT, Claude e Gemini) e, na rede, o agente do Cursor dentro do editor, com acesso ao repositório.

## Onde ajudou

### Linear

Após implementarmos o modelo linear, a IA apontou que não tínhamos costurado tudo dentro do `main.py` e que o formato não estava de acordo com o pedido no trabalho.

### Árvore de regressão

A IA alertou sobre a importância de adicionar uma função de seleção na árvore, como a do linear, para justificar a escolha dos parâmetros. (Este parágrafo estava na seção da Task 1 e foi apagado por engano no commit da rede; voltou aqui, na seção da Task 2.)

## Erros da IA que o grupo corrigiu

### Ressalva sem medida

O texto da rede no notebook dizia que o ganho em `HOBBIES` estava dentro da variação por semente, sem ter medido isso. Medimos: uma rede sozinha vai de MASE 0,785 a 0,859 conforme a semente, e outras cinco sementes dão 0,815, empatada com o linear (0,816). Os números substituíram a frase vaga. A medida foi só uma análise de sensibilidade, e a configuração da rede não mudou.

### Seção da Task 1 reescrita

Ao registrar a rede, a IA acrescentou o Cursor à lista de ferramentas da Task 1 e colocou as notas da Task 2 dentro da seção da Task 1, o que o enunciado da Task 2 não permite. A seção da Task 1 voltou a ser a entregue em 30/09, e o que é da Task 2 ficou nesta seção.

## Responsabilidade

O grupo responde por tudo o que foi entregue na Task 2, inclusive pelo código e pelos textos escritos com ajuda de IA. A escolha das colunas, da estratégia direta e dos hiperparâmetros, a conferência de que nada da validação entrou no ajuste e as comparações com o naive sazonal e o SARIMA foram revisadas e executadas localmente pelos integrantes antes da entrega.


---

# A2 — Revisão final pelo checklist

## Ferramentas usadas

Claude Code (Anthropic), no terminal, com acesso ao repositório. O agente principal (Claude Opus) conduziu o planejamento e a revisão; partes do código foram escritas por subagentes (Claude Sonnet e Opus) a partir de especificações escritas pelo agente principal e aprovadas pelo grupo.

## Onde ajudou

- **Leitura do checklist e diagnóstico do repositório:** a IA comparou cada item do `checklist-a2.pdf` com o código e o relatório e listou o que faltava (ACF/PACF só no nível, `d = 1` no texto contra `d = 0` no código, ordem do SARIMA fixada à mão, hiperparâmetros escolhidos pela média das três séries, ausência de Ridge/Lasso, de floresta/boosting e de arquitetura sequencial).
- **Planejamento:** cada decisão metodológica foi apresentada como pergunta com alternativas e escolhida pelo grupo (origens do backtest, métrica de escolha, regra do `d`, grade do AIC, restrições, estratégias direta e recursiva, conjuntos de colunas, famílias de árvore, arquiteturas da rede, janela como hiperparâmetro, épocas como hiperparâmetro).
- **SARIMA:** implementação dos testes ADF e KPSS, da grade de 144 ordens por AIC, da escada de otimizadores e da checagem de ajustes degenerados.
- **Features e classes:** blocos de colunas, previsão direta e recursiva, OLS, stepwise e best subset por blocos, Ridge, Lasso, SARIMAX, árvore, floresta, boosting, MLP, LSTM e GRU, todos escolhidos no mesmo backtest de 8 origens.
- **Testes:** testes automáticos (`pytest`) escritos antes do código, com foco em vazamento (o modelo só recebe y até a origem; na recursiva só a previsão volta como lag).

## Prompts representativos

1. "look at checklist-a2.pdf, projeto-task2, projeto-task1 and the repo state, i need to make this final delivery. i want you to go step by step with me in ALL decisions on how to make it."
2. "we will re-do the whole project, going step by step"
3. (escolha da regra do `d`) "ADF+KPSS, tie → d=0"
4. (rede) "Keep full grid" — depois de a IA mostrar que a grade completa custava ~10–13 horas de CPU.
5. (árvore) "Add depth 7 for GB" — depois de a IA mostrar que os vencedores estavam na borda da grade de profundidade.

## Erros da IA que o grupo corrigiu

### Ajustes degenerados do SARIMA aceitos como "convergidos"

Na primeira rodada, a seleção por AIC escolheu para `store_total` e `FOODS` ajustes com AIC exatamente 16 (log-verossimilhança 0), erros-padrão NaN ou zero, MA sazonal −2,0 e σ² de 1,8×10⁸. O critério "convergiu" do otimizador não bastava. Descartamos a rodada, passamos a exigir log-verossimilhança finita e não nula e erros-padrão finitos e positivos, e rodamos de novo. Na segunda rodada, o vencedor de `FOODS` ainda tinha erro-padrão relativo de 10⁻¹¹ no σ² (hessiana singular); acrescentamos o limite de 10⁻⁶ para o erro-padrão relativo.

### Número de origens do backtest

A especificação escrita pela IA pedia origens quinzenais de 2015-11-08 a 2016-02-28 e dizia que eram 8; são 9. Mantivemos o que o grupo tinha decidido (8 origens, a última janela terminando em 27/03) e a primeira origem passou para 2015-11-22.

### Frase do relatório que os números não sustentavam

No rascunho da comparação na validação, a IA escreveu que em `FOODS` as três classes superavam o SARIMA no MAE e no MASE. Na conferência com `metricas.csv`, a rede perde para o SARIMA nas três métricas (MAE 202,0 contra 184,7; MASE 0,590 contra 0,540). O texto foi corrigido, e esses números entraram na célula final do relatório, que falha se o texto e os arquivos divergirem.

### Ljung-Box sem graus de liberdade

O teste de Ljung-Box no lag 7 devolvia p = NaN para os SARIMA com até 10 coeficientes, porque os graus de liberdade (7 − p − q − P − Q) ficavam negativos. Os lags passaram a ser 14, 21 e 28.

## Responsabilidade

O grupo responde por tudo o que foi entregue na A2, inclusive pelo código e pelos textos escritos com ajuda de IA. Todas as escolhas de método foram feitas pelo grupo a partir de alternativas apresentadas; nenhuma escolha usou os 28 dias de validação. O código foi executado localmente e conferido com os scripts `checks/check_task1.py` e `checks/check_task2.py` antes da entrega.
