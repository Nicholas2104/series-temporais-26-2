"""Backtest multi-origem dentro do treino: único ponto de escolha de modelos.

Contrato de `prever`: `prever(y_hist, cov, datas_prev, serie, **params)` devolve um
np.ndarray 1-D com len(datas_prev) valores, ou um dict {rotulo: ndarray} quando um
único ajuste gera várias variantes (ex.: previsões em 50/100/200 épocas).
`rodar` entrega a `prever` SOMENTE `y` até a origem: este é o único ponto onde o
vazamento poderia ocorrer. Com n_jobs > 1, `prever` precisa ser picklável
(função de módulo, não lambda/closure).
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import H, ORIGENS
from .metricas import mase

COLUNAS = ["classe", "series", "candidato", "params", "origem", "mase", "erro"]
ERROS_CAPTURADOS = (ValueError, np.linalg.LinAlgError, RuntimeError, FloatingPointError)


@dataclass(frozen=True)
class Candidato:
    classe: str
    nome: str
    params: dict
    prever: Callable


def janelas(y: pd.Series, origens=ORIGENS, h: int = H):
    """Gera (origem, hist, futuro) com hist = y até a origem e futuro = h dias seguintes."""
    dia = pd.Timedelta(days=1)
    for origem in origens:
        hist = y.loc[:origem]
        futuro = y.loc[origem + dia: origem + h * dia]
        assert len(futuro) == h, f"janela incompleta na origem {origem.date()}"
        yield origem, hist, futuro


def _json(params: dict) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def _validar(yhat, n: int) -> np.ndarray:
    yhat = np.asarray(yhat, dtype=float)
    if yhat.shape != (n,):
        raise ValueError(f"previsão com formato {yhat.shape}, esperado ({n},)")
    if np.isnan(yhat).any():
        raise ValueError("previsão contém NaN")
    return yhat


def _linha(c: Candidato, nome: str, params: dict, serie: str, origem, mase_, erro: str) -> dict:
    return {"classe": c.classe, "series": serie, "candidato": nome, "params": _json(params),
            "origem": origem.strftime("%Y-%m-%d"), "mase": mase_, "erro": erro}


def _unidade(c: Candidato, serie: str, y: pd.Series, cov: pd.DataFrame, origens_pendentes) -> list[dict]:
    """Roda todas as origens de um (candidato, série)."""
    linhas = []
    for origem, hist, futuro in janelas(y, origens_pendentes):
        try:
            saida = c.prever(hist, cov, futuro.index, serie, **c.params)
            if isinstance(saida, dict):
                for rotulo, yhat in saida.items():
                    yhat = _validar(yhat, len(futuro))
                    linhas.append(_linha(c, f"{c.nome}|{rotulo}", {**c.params, "variante": rotulo},
                                         serie, origem, mase(futuro, yhat, hist), ""))
            else:
                yhat = _validar(saida, len(futuro))
                linhas.append(_linha(c, c.nome, c.params, serie, origem, mase(futuro, yhat, hist), ""))
        except ERROS_CAPTURADOS as e:
            linhas.append(_linha(c, c.nome, c.params, serie, origem, np.nan, str(e)))
    return linhas


def _feitos(df: pd.DataFrame) -> set:
    """Combos (nome base, série, origem) já presentes no cache."""
    base = df["candidato"].str.split("|", n=1).str[0]
    return set(zip(base, df["series"], df["origem"]))


def rodar(candidatos, treino: pd.DataFrame, cov: pd.DataFrame, series, arquivo: Path,
          n_jobs: int = 1) -> pd.DataFrame:
    arquivo = Path(arquivo)
    if arquivo.exists():
        cache = pd.read_csv(arquivo, keep_default_na=False, na_values=[""],
                            dtype={"erro": str, "params": str, "origem": str})
        cache["erro"] = cache["erro"].fillna("")
    else:
        cache = pd.DataFrame(columns=COLUNAS)
    feitos = _feitos(cache)

    unidades = []
    for c in candidatos:
        for serie in series:
            pend = [o for o in ORIGENS if (c.nome, serie, o.strftime("%Y-%m-%d")) not in feitos]
            if pend:
                unidades.append((c, serie, pd.DatetimeIndex(pend)))

    novos = [cache] if len(cache) else []
    if unidades:
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        resultados = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_unidade)(c, serie, treino[serie], cov, pend) for c, serie, pend in unidades)
        for linhas in resultados:  # o processo pai grava, bloco a bloco
            bloco = pd.DataFrame(linhas, columns=COLUNAS)
            bloco.to_csv(arquivo, mode="a", header=not arquivo.exists(), index=False)
            novos.append(bloco)
    return pd.concat(novos, ignore_index=True) if novos else cache


def resumo(df: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        m = g["mase"]
        n = int(m.notna().sum())
        ep = m.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        n_erros = int(m.isna().sum())
        return pd.Series({"media": m.mean(), "ep": ep, "n_origens": n, "n_erros": n_erros,
                          "completo": n == len(ORIGENS) and n_erros == 0})

    chaves = ["classe", "series", "candidato", "params"]
    return df.groupby(chaves, sort=True)[["mase"]].apply(agg).reset_index()


def vencedor(res: pd.DataFrame, serie: str, classe: str | None = None) -> dict:
    sel = res[(res["series"] == serie) & res["completo"].astype(bool)]
    if classe is not None:
        sel = sel[sel["classe"] == classe]
    if sel.empty:
        raise ValueError(f"nenhum candidato completo para {serie} (classe={classe})")
    sel = sel.sort_values("media")
    a = sel.iloc[0]
    b = sel.iloc[1] if len(sel) > 1 else None
    media_b = None if b is None else float(b["media"])
    return {"classe": a["classe"], "candidato": a["candidato"], "params": json.loads(a["params"]),
            "media": float(a["media"]), "ep": float(a["ep"]),
            "segundo": None if b is None else b["candidato"], "media_segundo": media_b,
            "empate": media_b is not None and (media_b - float(a["media"])) < float(a["ep"])}
