"""Campeão por série (estágio final da seleção): usa só o backtest dentro do treino.

Lê os backtests das quatro famílias, escolhe o melhor candidato de cada classe e, entre
esses cinco vencedores, o campeão por MASE médio. Grava `resumo_backtest.csv` e
`escolhas.json`, que o `main.py` consome para publicar o desempenho na validação.
"""
import json

import pandas as pd

from .backtest import resumo, vencedor
from .config import RESULTADOS

CLASSES = ("naive_sazonal", "sarima", "linear", "arvore", "rede")
ARQUIVOS = ("sarima", "linear", "arvore", "rede")  # backtest_sarima.csv traz também naive_sazonal


def escolher(res: pd.DataFrame) -> dict:
    """Recebe o `resumo` do backtest e devolve {serie: {classe: vencedor, ..., "campeao": vencedor}}."""
    escolhas = {}
    for serie in sorted(res["series"].unique()):
        por_classe = {}
        for classe in CLASSES:
            try:
                por_classe[classe] = vencedor(res, serie, classe)
            except ValueError as e:
                raise ValueError(f"estágio campeao: {e}; rode o estágio da classe '{classe}'") from e
        # vice e flag de empate comparam o campeão só com os vencedores de classe
        linhas = res[res["series"].eq(serie) & res.apply(
            lambda r: any(r["classe"] == c and r["candidato"] == v["candidato"]
                          and r["params"] == json.dumps(v["params"], sort_keys=True, default=str)
                          for c, v in por_classe.items()), axis=1)]
        escolhas[serie] = {**por_classe, "campeao": vencedor(linhas, serie)}
    return escolhas


def estagio(n_jobs: int) -> None:
    partes = []
    for nome in ARQUIVOS:
        arquivo = RESULTADOS / f"backtest_{nome}.csv"
        if not arquivo.exists():
            raise FileNotFoundError(f"estágio campeao: falta {arquivo}; rode `python selecao.py {nome}`")
        partes.append(pd.read_csv(arquivo, keep_default_na=False, na_values=[""],
                                  dtype={"erro": str, "params": str, "origem": str}))
    res = resumo(pd.concat(partes, ignore_index=True))
    res.to_csv(RESULTADOS / "resumo_backtest.csv", index=False)
    escolhas = escolher(res)
    (RESULTADOS / "escolhas.json").write_text(json.dumps(escolhas, indent=2, ensure_ascii=False))
