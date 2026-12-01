"""Estágio 2 do pipeline: ajusta os modelos escolhidos no treino e publica a validação.

Os hiperparâmetros vêm de `resultados/escolhas.json` (gerado por `python selecao.py tudo`,
com base apenas no backtest dentro do treino). Aqui nada é escolhido: a validação só é
usada para PUBLICAR o desempenho. Todos os ajustes usam apenas o treino (até 2016-03-27).
"""
import os

# BLAS com 1 thread: o número de threads muda a ordem das somas em ponto flutuante e,
# com ela, o caminho do otimizador do SARIMA; fixar deixa metricas.csv reproduzível.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from src import arvore, linear, rede
from src.baselines import get_baseline
from src.config import RESULTADOS
from src.dados import SERIES, carregar_covariaveis, carregar_split
from src.diagnostico import figura_diagnostico
from src.metricas import mae, mase, rmse
from src.sarima import prever_sarima

BASELINES = ["media", "naive", "naive_sazonal", "drift"]
CLASSES_ESCOLHIDAS = ["sarima", "linear", "arvore", "rede"]


def carregar_escolhas(caminho: Path) -> dict:
    """Lê e valida o escolhas.json (3 séries x sarima/linear/arvore/rede)."""
    ajuda = "rode `python selecao.py tudo` para gerá-lo"
    if not Path(caminho).is_file():
        raise FileNotFoundError(f"escolhas não encontradas em {caminho}: {ajuda}")
    escolhas = json.loads(Path(caminho).read_text())
    faltas = [f"{s}/{c}" for s in SERIES for c in CLASSES_ESCOLHIDAS
              if c not in escolhas.get(s, {})]
    if faltas:
        raise ValueError(f"{caminho} incompleto (falta {', '.join(faltas)}): {ajuda}")
    return escolhas


def main(escolhas: Path = RESULTADOS / "escolhas.json", saida: Path = Path("."),
         figuras: Path = Path("figuras")) -> None:
    escolhas = carregar_escolhas(escolhas)
    saida, figuras = Path(saida), Path(figuras)
    saida.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)

    treino, val = carregar_split()
    cov = carregar_covariaveis()
    datas_val = val.index

    previsoes, metricas = [], []

    def registrar(serie: str, modelo: str, yhat) -> None:
        """Guarda a previsão de validação e as métricas (MASE com escala do treino)."""
        y_va, y_tr = val[serie], treino[serie]
        previsoes.extend({"date": dt.strftime("%Y-%m-%d"), "series": serie, "modelo": modelo,
                          "yhat": float(p)} for dt, p in zip(datas_val, yhat))
        m = {"series": serie, "modelo": modelo, "mae": mae(y_va, yhat),
             "rmse": rmse(y_va, yhat), "mase": mase(y_va, yhat, y_tr)}
        metricas.append(m)
        print(f"{serie:12} {modelo:14} mae={m['mae']:.1f} rmse={m['rmse']:.1f} mase={m['mase']:.3f}")

    for serie in SERIES:
        y_tr = treino[serie]
        figura_diagnostico(y_tr, nome=serie, salvar=str(figuras / f"diagnostico_{serie}.png"))

        for nome in BASELINES:
            registrar(serie, nome, get_baseline(nome)(y_tr, len(datas_val)))

        esc = escolhas[serie]
        registrar(serie, "sarima", prever_sarima(y_tr, cov, datas_val, serie, **esc["sarima"]["params"]))
        for nome, modulo in (("linear", linear), ("arvore", arvore), ("rede", rede)):
            registrar(serie, nome, modulo.prever_config(esc[nome]["params"], y_tr, cov, datas_val, serie))

    pd.DataFrame(previsoes).to_csv(saida / "previsoes_validacao.csv", index=False)
    pd.DataFrame(metricas).to_csv(saida / "metricas.csv", index=False)


if __name__ == "__main__":
    main()
