"""Classe linear da Tarefa 3: OLS, Ridge, Lasso, stepwise por blocos e regressão com erros SARIMA.

Todos os candidatos da classe são pontuados no mesmo CSV (`backtest_linear.csv`).
Ridge/Lasso padronizam as colunas dentro do Pipeline (na janela de ajuste).
"""
import itertools
import json
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import backtest
from .backtest import Candidato, resumo, rodar, vencedor
from .config import PERIODO, RESULTADOS
from .dados import SERIES, carregar_covariaveis, carregar_split
from .features import (BLOCOS, CONJUNTOS, ESTRATEGIAS, JANELAS, matriz_futura_direta, preparar,
                       prever_tabular)
from .sarima import escada, ljungbox, problema_ajuste, residuos_uteis

CLASSE = "linear"
ALPHAS = np.logspace(-3, 3, 13)
MAX_ITER_LASSO = 50_000
BLOCOS_SARIMAX = ("feriado", "snap", "evento", "preco")
BLOCO_INICIAL = "dow"
BLOCOS_SUBSET = BLOCOS  # todos os blocos entram na busca exaustiva
LAGS_LB_OLS = [7, 14, 28]
LAGS_LB_SARIMAX = [14, 21, 28]  # lag 7 não tem graus de liberdade com p+q+P+Q > 0
ARQUIVO_BACKTEST = "backtest_linear.csv"
ARQUIVO_ORDENS = RESULTADOS / "sarima_ordens.json"  # monkeypatchável nos testes


# ---------------------------------------------------------------- modelos tabulares

def _criar_modelo(modelo: str, alpha=None):
    """Fábrica de módulo (picklável via partial)."""
    if modelo == "ols":
        return LinearRegression()
    cls = {"ridge": Ridge, "lasso": Lasso}[modelo]
    kw = {"max_iter": MAX_ITER_LASSO} if modelo == "lasso" else {}
    return Pipeline([("padroniza", StandardScaler()), ("reg", cls(alpha=alpha, **kw))])


# ---------------------------------------------------------------- regressão com erros SARIMA

def _ordens(serie: str) -> dict:
    if not ARQUIVO_ORDENS.exists():
        raise FileNotFoundError(f"{ARQUIVO_ORDENS} não existe: rode `python selecao.py sarima` primeiro")
    return json.loads(ARQUIVO_ORDENS.read_text())[serie]


def _exog_fit(ctx):
    """Colunas de ajuste sem as constantes (ex.: bloco que não varia na amostra)."""
    X = ctx.X
    return X.loc[:, X.nunique() > 1]


def _ajuste_sarimax(y, X, ordem, sazonal, maxiter, metodo="lbfgs", inicio=None):
    m = SARIMAX(np.asarray(y, dtype=float), exog=np.asarray(X, dtype=float), order=tuple(ordem),
                seasonal_order=tuple(sazonal), trend="n", enforce_stationarity=True,
                enforce_invertibility=True)
    return m.fit(disp=False, maxiter=maxiter, method=metodo, start_params=inicio)


def ajustar_sarimax(y, X, ordem, sazonal):
    """Mesma regra de `sarima.ajustar`: escada de otimizadores; RuntimeError se inválido."""
    res = escada(lambda maxiter, metodo, inicio: _ajuste_sarimax(y, X, ordem, sazonal, maxiter, metodo, inicio))
    motivo = problema_ajuste(res)
    if motivo:
        raise RuntimeError(f"SARIMAX{tuple(ordem)}x{tuple(sazonal)} inválido: {motivo}")
    return res


def _prever_sarimax(y_hist, cov, datas_prev, serie, ordem, sazonal, blocos) -> np.ndarray:
    ctx = preparar(y_hist, cov, serie, blocos, "direta", None)
    X = _exog_fit(ctx)
    res = ajustar_sarimax(ctx.y, X, ordem, sazonal)
    Xf = matriz_futura_direta(ctx, datas_prev)[X.columns]
    p = np.asarray(res.forecast(len(datas_prev), exog=np.asarray(Xf, dtype=float)), dtype=float)
    return np.clip(p, 0, None)


# ---------------------------------------------------------------- contrato do backtest

def prever_linear(y_hist, cov, datas_prev, serie, modelo, estrategia=None, janela=None,
                  blocos=None, alpha=None, ordem=None, sazonal=None) -> np.ndarray:
    if modelo == "sarimax":
        return _prever_sarimax(y_hist, cov, datas_prev, serie, ordem, sazonal,
                               tuple(blocos or BLOCOS_SARIMAX))
    if modelo not in ("ols", "ridge", "lasso"):
        raise ValueError(f"modelo desconhecido: {modelo}")
    blocos = tuple(blocos or CONJUNTOS["D"])
    return prever_tabular(partial(_criar_modelo, modelo, alpha), y_hist, cov, datas_prev, serie,
                          blocos, estrategia, janela)


def prever_config(params: dict, y_hist, cov, datas_prev, serie) -> np.ndarray:
    """Reajusta uma configuração vencedora (params do backtest) e prevê datas_prev."""
    return prever_linear(y_hist, cov, datas_prev, serie, **params)


# ---------------------------------------------------------------- candidatos

def _sufixo_janela(janela) -> str:
    return "j" + ("tudo" if janela is None else str(janela))


def candidatos_base() -> list[Candidato]:
    lista = []
    for estrategia, conj, janela in itertools.product(ESTRATEGIAS, CONJUNTOS, JANELAS):
        params = {"modelo": "ols", "estrategia": estrategia, "janela": janela,
                  "blocos": list(CONJUNTOS[conj])}
        lista.append(Candidato(CLASSE, f"ols_{estrategia}_{conj}_{_sufixo_janela(janela)}", params,
                               prever_linear))
    for modelo, alpha, estrategia, janela in itertools.product(("ridge", "lasso"), ALPHAS, ESTRATEGIAS, JANELAS):
        alpha = float(alpha)
        params = {"modelo": modelo, "estrategia": estrategia, "janela": janela,
                  "blocos": list(CONJUNTOS["D"]), "alpha": alpha}
        lista.append(Candidato(CLASSE, f"{modelo}_{estrategia}_a{alpha:g}_{_sufixo_janela(janela)}",
                               params, prever_linear))
    return lista


def candidatos_sarimax() -> dict[str, Candidato]:
    out = {}
    for serie in SERIES:
        o = _ordens(serie)
        params = {"modelo": "sarimax", "estrategia": "direta", "janela": None,
                  "blocos": list(BLOCOS_SARIMAX), "ordem": list(o["ordem"]), "sazonal": list(o["sazonal"])}
        out[serie] = Candidato(CLASSE, "sarimax", params, prever_linear)
    return out


# ---------------------------------------------------------------- stepwise por blocos

def _nome_blocos(estrategia, janela, blocos) -> str:
    return f"ols_{estrategia}_{_sufixo_janela(janela)}_[{'+'.join(sorted(blocos))}]"


def _candidato_blocos(estrategia, janela, blocos) -> Candidato:
    params = {"modelo": "ols", "estrategia": estrategia, "janela": janela,
              "blocos": [b for b in BLOCOS if b in blocos]}
    return Candidato(CLASSE, _nome_blocos(estrategia, janela, blocos), params, prever_linear)


def stepwise(serie, treino, cov, arquivo, estrategia, janela, n_jobs=1) -> list[dict]:
    """Forward stepwise por blocos (OLS) pela MASE média do backtest; para quando nada melhora."""
    def medias(conjuntos):
        cands = [_candidato_blocos(estrategia, janela, c) for c in conjuntos]
        res = resumo(rodar(cands, treino, cov, [serie], arquivo, n_jobs))
        m = res[res["series"] == serie].set_index("candidato")  # o cache traz todas as séries
        return {tuple(c): (float(m.loc[_nome_blocos(estrategia, janela, c), "media"])
                           if _nome_blocos(estrategia, janela, c) in m.index
                           and bool(m.loc[_nome_blocos(estrategia, janela, c), "completo"]) else np.inf)
                for c in conjuntos}

    atual = (BLOCO_INICIAL,)
    melhor = medias([atual])[atual]
    linhas = [{"series": serie, "passo": 0, "bloco_adicionado": BLOCO_INICIAL,
               "blocos": "+".join(atual), "media": melhor}]
    while True:
        restantes = [b for b in BLOCOS if b not in atual]
        if not restantes:
            break
        tentativas = [atual + (b,) for b in restantes]
        m = medias(tentativas)
        cand = min(tentativas, key=lambda t: m[tuple(t)])
        if not m[cand] < melhor:
            break
        atual, melhor = cand, m[cand]
        linhas.append({"series": serie, "passo": len(linhas), "bloco_adicionado": cand[-1],
                       "blocos": "+".join(sorted(atual)), "media": melhor})
    return linhas


def subconjuntos(blocos=None) -> list[tuple]:
    """Todos os subconjuntos não vazios dos blocos (2^8 − 1 = 255)."""
    blocos = tuple(BLOCOS_SUBSET if blocos is None else blocos)
    return [c for k in range(1, len(blocos) + 1) for c in itertools.combinations(blocos, k)]


def melhor_subconjunto(serie, treino, cov, arquivo, estrategia, janela, n_jobs=1) -> pd.DataFrame:
    """Best subset por blocos (OLS): todos os subconjuntos no mesmo backtest, ordenados pela
    MASE média. Usa os mesmos nomes do stepwise, então o cache reaproveita o que já rodou."""
    subs = subconjuntos()
    cands = [_candidato_blocos(estrategia, janela, c) for c in subs]
    res = resumo(rodar(cands, treino, cov, [serie], arquivo, n_jobs))
    res = res[(res["series"] == serie) & res["completo"].astype(bool)].set_index("candidato")
    linhas = []
    for c in subs:
        nome = _nome_blocos(estrategia, janela, c)
        if nome in res.index:
            linhas.append({"series": serie, "blocos": "+".join(sorted(c)), "n_blocos": len(c),
                           "media": float(res.loc[nome, "media"]), "ep": float(res.loc[nome, "ep"])})
    return pd.DataFrame(linhas, columns=["series", "blocos", "n_blocos", "media", "ep"]) \
        .sort_values("media", ignore_index=True)


# ---------------------------------------------------------------- Ljung-Box

def residuos_ols(y, cov, serie, estrategia, janela, blocos) -> pd.Series:
    """Resíduos dentro da amostra do OLS reajustado no treino completo."""
    ctx = preparar(y, cov, serie, blocos, estrategia, janela)
    modelo = LinearRegression().fit(ctx.X, ctx.y)
    return ctx.y - modelo.predict(ctx.X)


def ljungbox_sarimax(y, cov, serie, ordem, sazonal, blocos=BLOCOS_SARIMAX) -> pd.DataFrame:
    ctx = preparar(y, cov, serie, tuple(blocos), "direta", None)
    res = ajustar_sarimax(ctx.y, _exog_fit(ctx), ordem, sazonal)
    r = residuos_uteis(res, ordem[1], sazonal[1], sazonal[3])
    p, _, q = ordem
    P, _, Q, _ = sazonal
    return ljungbox(r, model_df=p + q + P + Q, lags=LAGS_LB_SARIMAX)


# ---------------------------------------------------------------- estágio

def _melhor_ols(res: pd.DataFrame, serie: str) -> dict:
    nomes = {c.nome for c in candidatos_base() if c.params["modelo"] == "ols"}
    sel = res[res["candidato"].isin(nomes)]
    return vencedor(sel, serie, CLASSE)["params"]


def estagio(n_jobs: int) -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    treino, _ = carregar_split()
    cov = carregar_covariaveis()
    arquivo = RESULTADOS / ARQUIVO_BACKTEST

    rodar(candidatos_base(), treino, cov, SERIES, arquivo, n_jobs)
    sarimax = candidatos_sarimax()
    for serie in SERIES:
        rodar([sarimax[serie]], treino, cov, [serie], arquivo, n_jobs)
    res = resumo(rodar([], treino, cov, SERIES, arquivo, n_jobs))

    passos, lbs, subsets = [], [], []
    for serie in SERIES:
        p = _melhor_ols(res, serie)
        passos += stepwise(serie, treino, cov, arquivo, p["estrategia"], p["janela"], n_jobs)
        subsets.append(melhor_subconjunto(serie, treino, cov, arquivo, p["estrategia"], p["janela"], n_jobs))
        r = residuos_ols(treino[serie], cov, serie, p["estrategia"], p["janela"], p["blocos"])
        lbs.append(ljungbox(r, model_df=0, lags=LAGS_LB_OLS).assign(series=serie, modelo="ols"))
        s = sarimax[serie].params
        lbs.append(ljungbox_sarimax(treino[serie], cov, serie, s["ordem"], s["sazonal"])
                   .assign(series=serie, modelo="sarimax"))

    pd.DataFrame(passos, columns=["series", "passo", "bloco_adicionado", "blocos", "media"]).to_csv(
        RESULTADOS / "stepwise_linear.csv", index=False)
    pd.concat(subsets, ignore_index=True).to_csv(RESULTADOS / "subset_linear.csv", index=False)
    pd.concat(lbs, ignore_index=True)[["series", "modelo", "lag", "stat", "p"]].to_csv(
        RESULTADOS / "ljungbox_linear.csv", index=False)

    res = resumo(rodar([], treino, cov, SERIES, arquivo, n_jobs))
    for serie in SERIES:
        v = vencedor(res, serie, CLASSE)
        print(f"{serie}: {v['candidato']} MASE={v['media']:.4f} ± {v['ep']:.4f}")
