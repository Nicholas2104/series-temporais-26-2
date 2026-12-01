from pathlib import Path

import pandas as pd

PERIODO = 7
H = 28
# 8 origens de backtest espaçadas de 14 dias; a última janela (2016-02-29..2016-03-27)
# termina exatamente no fim do treino.
ORIGENS = pd.date_range("2015-11-22", "2016-02-28", freq="14D")
SEMENTES = (0, 1, 2)
RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
