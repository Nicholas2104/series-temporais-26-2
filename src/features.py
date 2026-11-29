"""Features por blocos e laços de previsão direta/recursiva (Tarefa 3).

Regra de ouro: o y observado depois da origem (último dia de y_hist) nunca entra
em uma feature. Só as previsões do próprio modelo realimentam a estratégia recursiva.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

PRECO = {
    "store_total": "preco_store_total",
    "FOODS": "preco_FOODS",
    "HOBBIES": "preco_HOBBIES",
}

BLOCOS = ("dow", "feriado", "fourier", "snap", "evento", "preco", "lags", "medias_lag")
_BASE = ("dow", "feriado", "fourier", "snap", "evento", "preco")
CONJUNTOS = {
    "A": _BASE,
    "B": _BASE + ("lags",),
    "C": _BASE + ("medias_lag",),
    "D": _BASE + ("lags", "medias_lag"),
}
ESTRATEGIAS = ("direta", "recursiva")
JANELAS = (365, 730, None)

K_FOURIER = 3
HORIZONTE = 28

# defasagens usadas em cada estratégia
_LAGS = {"direta": (28, 35), "recursiva": (1, 7, 14, 28)}
_MEDIAS = {
    "direta": {"media_mesmo_dia": (28, 35, 42, 49)},
    "recursiva": {"media_7": tuple(range(1, 8)), "media_mesmo_dia": (7, 14, 21, 28)},
}


@dataclass
class Contexto:
    X: pd.DataFrame
    y: pd.Series
    y_hist: pd.Series
    cov: pd.DataFrame
    serie: str
    blocos: tuple
    estrategia: str
    janela: Optional[int]
    preco_media: Optional[float]
    preco_desvio: Optional[float]

    @property
    def origem(self) -> pd.Timestamp:
        return self.y_hist.index[-1]


def _defasado(y: pd.Series, idx: pd.DatetimeIndex, k: int) -> np.ndarray:
    return y.reindex(idx - pd.Timedelta(days=k)).to_numpy(dtype=float)


def _evento(sub: pd.DataFrame) -> np.ndarray:
    tem = pd.Series(False, index=sub.index)
    for c in ("event_type_1", "event_type_2"):
        if c in sub.columns:
            col = sub[c].astype("string").str.strip()
            tem |= (col.notna() & (col != "")).fillna(False)
    return tem.to_numpy(dtype=float)


def _construir(idx, y, cov, serie, blocos, estrategia, preco_media, preco_desvio) -> pd.DataFrame:
    """Matriz de features para as datas idx; y só é consultado em idx - lag."""
    idx = pd.DatetimeIndex(idx)
    sub = cov.reindex(idx)
    cols = {}
    if "dow" in blocos:
        for d in range(6):  # domingo é a referência
            cols[f"dow_{d}"] = (idx.dayofweek == d).astype(float)
    if "feriado" in blocos:
        cols["natal"] = ((idx.month == 12) & (idx.day == 25)).astype(float)
        cols["vespera_natal"] = ((idx.month == 12) & (idx.day == 24)).astype(float)
    if "fourier" in blocos:
        ang = 2 * np.pi * idx.dayofyear.to_numpy() / 365.25
        for j in range(1, K_FOURIER + 1):
            cols[f"sin_{j}"] = np.sin(j * ang)
            cols[f"cos_{j}"] = np.cos(j * ang)
    if "snap" in blocos:
        cols["snap_CA"] = sub["snap_CA"].fillna(0).astype(float).to_numpy()
    if "evento" in blocos:
        cols["evento"] = _evento(sub)
    if "preco" in blocos and preco_media is not None:
        cols["preco_z"] = ((_preco(cov, serie).reindex(idx).ffill().bfill() - preco_media) / preco_desvio).to_numpy()
    if "lags" in blocos:
        for k in _LAGS[estrategia]:
            cols[f"lag_{k}"] = _defasado(y, idx, k)
    if "medias_lag" in blocos:
        for nome, ks in _MEDIAS[estrategia].items():
            cols[nome] = np.mean([_defasado(y, idx, k) for k in ks], axis=0)
    return pd.DataFrame(cols, index=idx)


def _preco(cov: pd.DataFrame, serie: str) -> pd.Series:
    return cov[PRECO[serie]].astype(float).ffill().bfill()


def preparar(y_hist, cov, serie, blocos, estrategia, janela) -> Contexto:
    if estrategia not in ESTRATEGIAS:
        raise ValueError(f"estratégia desconhecida: {estrategia}")
    blocos = tuple(b for b in BLOCOS if b in blocos)  # ordem estável
    y_hist = y_hist.astype(float)
    y_fit = y_hist.iloc[-janela:] if janela else y_hist

    # preço sem estatística de preço: construído sem a coluna e depois z-score só no treino
    X = _construir(y_fit.index, y_hist, cov, serie, tuple(b for b in blocos if b != "preco"), estrategia, None, None)
    usa_lag = "lags" in blocos or "medias_lag" in blocos
    if usa_lag:
        validas = ~X.filter(regex=r"^(lag_|media_)").isna().any(axis=1)
        X = X[validas.to_numpy()]
    y = y_fit.loc[X.index]

    media = desvio = None
    if "preco" in blocos:
        p = _preco(cov, serie).reindex(X.index).ffill().bfill()
        m, s = float(p.mean()), float(p.std())
        if np.isfinite(s) and s > 0:
            media, desvio = m, s
    X = _construir(X.index, y_hist, cov, serie, blocos, estrategia, media, desvio)
    return Contexto(X, y, y_hist, cov, serie, blocos, estrategia, janela, media, desvio)


def matriz_futura_direta(ctx: Contexto, datas_prev) -> pd.DataFrame:
    if ctx.estrategia != "direta":
        raise ValueError("matriz_futura_direta só vale para a estratégia direta")
    idx = pd.DatetimeIndex(datas_prev)
    if (idx > ctx.origem + pd.Timedelta(days=HORIZONTE)).any():
        raise ValueError(f"datas além de {HORIZONTE} dias após a origem")
    X = _construir(idx, ctx.y_hist, ctx.cov, ctx.serie, ctx.blocos, "direta", ctx.preco_media, ctx.preco_desvio)
    return X[ctx.X.columns]


def prever_recursivo(prever_linha: Callable[[pd.DataFrame], np.ndarray], ctx: Contexto, datas_prev) -> np.ndarray:
    if ctx.estrategia != "recursiva":
        raise ValueError("prever_recursivo só vale para a estratégia recursiva")
    y_ext = ctx.y_hist.copy()
    saida = []
    for d in pd.DatetimeIndex(datas_prev):
        X = _construir([d], y_ext, ctx.cov, ctx.serie, ctx.blocos, "recursiva", ctx.preco_media, ctx.preco_desvio)
        yhat = max(float(np.asarray(prever_linha(X[ctx.X.columns]), dtype=float).ravel()[0]), 0.0)
        y_ext.loc[d] = yhat  # a previsão, nunca o valor real, realimenta os lags
        saida.append(yhat)
    return np.asarray(saida, dtype=float)


def prever_tabular(fabrica, y_hist, cov, datas_prev, serie, blocos, estrategia, janela) -> np.ndarray:
    ctx = preparar(y_hist, cov, serie, blocos, estrategia, janela)
    modelo = fabrica()
    modelo.fit(ctx.X, ctx.y)
    if estrategia == "direta":
        p = np.asarray(modelo.predict(matriz_futura_direta(ctx, datas_prev)), dtype=float).ravel()
    else:
        p = prever_recursivo(modelo.predict, ctx, datas_prev)
    return np.clip(p, 0, None)
