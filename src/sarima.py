"""SARIMA identificado "pelo livro": D=1 (m=7) do diagnóstico, d por ADF+KPSS em ∇7 y,
busca em grade de (p,q,P,Q) por AIC, diagnóstico dos resíduos e backtest multi-origem.

A ordem é escolhida UMA vez no treino completo; em cada origem do backtest só os
coeficientes são reestimados (`prever_sarima`).
"""
import json
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from . import baselines
from .backtest import Candidato, janelas, rodar
from .config import H, ORIGENS, PERIODO, RESULTADOS
from .dados import SERIES, carregar_covariaveis, carregar_split
from .diagnostico import figura_diferenciada, figura_residuos

ERROS_AJUSTE = (ValueError, np.linalg.LinAlgError, RuntimeError)
LIMIAR_UNIDADE = 0.95
LIMIAR_EP_RELATIVO = 1e-6
LAGS_LB = [14, 21, 28]  # lag 7 ficaria sem graus de liberdade com até 10 coeficientes
COLUNAS_GRADE = ["p", "d", "q", "P", "D", "Q", "aic", "convergiu", "valido", "motivo", "erro", "aviso"]


# ---------------------------------------------------------------- raiz unitária (d)

def regra_d(p_adf: float, p_kpss: float) -> int:
    """d=0 se ADF rejeita e KPSS não rejeita; d=1 se o inverso; discordância -> d=0."""
    if p_adf >= 0.05 and p_kpss <= 0.05:
        return 1
    return 0


def decidir_d(y, m: int = PERIODO) -> dict:
    y = np.asarray(y, dtype=float)
    z = y[m:] - y[:-m]
    adf_stat, adf_p = adfuller(z, autolag="AIC", result_object=False)[:2]
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        kpss_stat, kpss_p, _, _ = kpss(z, regression="c", nlags="auto", store=False, result_object=False)
    aviso = " | ".join(str(a.message) for a in avisos)
    d = regra_d(adf_p, kpss_p)
    rej_adf, rej_kpss = adf_p < 0.05, kpss_p <= 0.05
    if rej_adf and not rej_kpss:
        veredito = "ADF rejeita raiz unitária e KPSS não rejeita estacionariedade: estacionária"
    elif not rej_adf and rej_kpss:
        veredito = "ADF não rejeita raiz unitária e KPSS rejeita estacionariedade: raiz unitária"
    else:
        veredito = "testes discordam: tie-break pré-declarado d=0"
    return {"adf_stat": float(adf_stat), "adf_p": float(adf_p), "kpss_stat": float(kpss_stat),
            "kpss_p": float(kpss_p), "aviso": aviso, "veredito": veredito, "d": d}


# ---------------------------------------------------------------- ajuste

def _ajuste_bruto(y, ordem, sazonal, maxiter, metodo="lbfgs", inicio=None):
    modelo = SARIMAX(np.asarray(y, dtype=float), order=tuple(ordem), seasonal_order=tuple(sazonal),
                     trend="n", enforce_stationarity=True, enforce_invertibility=True)
    return modelo.fit(disp=False, maxiter=maxiter, method=metodo, start_params=inicio)


def _convergiu(res) -> bool:
    return bool(res.mle_retvals["converged"])


def problema_ajuste(res) -> str:
    """'' se o ajuste é utilizável; senão o motivo.

    "Convergiu" não basta: há ajustes em que o otimizador para com log-verossimilhança
    exatamente 0 (AIC = 2k) e erros-padrão NaN/0. Esses ajustes ganhariam qualquer
    ranking por AIC, então ficam na tabela marcados e fora da escolha.
    """
    if not _convergiu(res):
        return "não convergiu"
    if not (np.isfinite(res.llf) and np.isfinite(res.aic)) or res.llf == 0:
        return "log-verossimilhança degenerada"
    bse = np.asarray(res.bse, dtype=float)
    if not (np.isfinite(bse).all() and (bse > 0).all()):
        return "erro-padrão não finito ou não positivo"
    valores = np.abs(np.asarray(res.params, dtype=float))
    if ((bse / np.where(valores > 0, valores, np.inf)) < LIMIAR_EP_RELATIVO).any():
        return "erro-padrão degenerado (relativo < 1e-6: hessiana singular)"
    return ""


# escada de otimizadores ("restrições ligadas, com mais iterações")
ESCADA = [(200, "lbfgs"), (1000, "lbfgs"), (5000, "nm")]


def escada(ajuste):
    """Tenta L-BFGS 200 -> L-BFGS 1000 -> Nelder-Mead 5000 (+ L-BFGS a partir dele).

    `ajuste(maxiter, metodo, inicio)` devolve um resultado do statsmodels. Retorna o
    primeiro ajuste válido; se nenhum for, devolve o último (inválido) para o chamador
    registrar o motivo. Erros numéricos de uma tentativa passam para a próxima.
    """
    res, ultimo_erro = None, None
    for maxiter, metodo in ESCADA:
        try:
            res = ajuste(maxiter, metodo, None)
            if problema_ajuste(res) == "":
                return res
            if metodo == "nm":  # polimento: L-BFGS partindo do ponto do Nelder-Mead
                res = ajuste(1000, "lbfgs", np.asarray(res.params, dtype=float))
                if problema_ajuste(res) == "":
                    return res
        except ERROS_AJUSTE as e:
            ultimo_erro = e
    if res is None:
        raise ultimo_erro
    return res


def _ajustar_com_retry(y, ordem, sazonal):
    return escada(lambda maxiter, metodo, inicio: _ajuste_bruto(y, ordem, sazonal, maxiter, metodo, inicio))


def ajustar(y, ordem, sazonal):
    """Ajusta com a escada de otimizadores; RuntimeError se nenhum ajuste for válido."""
    res = _ajustar_com_retry(y, ordem, sazonal)
    motivo = problema_ajuste(res)
    if motivo:
        raise RuntimeError(f"SARIMA{tuple(ordem)}x{tuple(sazonal)} inválido: {motivo}")
    return res


def _linha_grade(y, p, d, q, P, D, Q, m):
    base = {"p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q,
            "aic": np.nan, "convergiu": False, "valido": False, "motivo": "", "erro": "", "aviso": ""}
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        try:
            res = _ajustar_com_retry(y, (p, d, q), (P, D, Q, m))
            base["aic"] = float(res.aic)
            base["convergiu"] = _convergiu(res)
            base["motivo"] = problema_ajuste(res)
            base["valido"] = base["motivo"] == ""
        except ERROS_AJUSTE as e:
            base["erro"] = f"{type(e).__name__}: {e}"
    base["aviso"] = " | ".join(sorted({str(a.message).strip()[:200] for a in avisos
                                       if "onverge" in a.category.__name__ or "onverge" in str(a.message)}))
    return base


def grade(y, d: int, D: int = 1, m: int = PERIODO, p_max: int = 3, q_max: int = 3,
          P_max: int = 2, Q_max: int = 2, n_jobs: int = 1) -> pd.DataFrame:
    """Um ajuste por (p,q,P,Q), com d e D fixos. Só o AIC de ajustes com mesmo (d,D) é comparável."""
    y = np.asarray(y, dtype=float)
    combos = list(product(range(p_max + 1), range(q_max + 1), range(P_max + 1), range(Q_max + 1)))
    linhas = Parallel(n_jobs=n_jobs)(
        delayed(_linha_grade)(y, p, d, q, P, D, Q, m) for p, q, P, Q in combos)
    return pd.DataFrame(linhas, columns=COLUNAS_GRADE)


def ordem_backtestavel(y, tab: pd.DataFrame, origens=ORIGENS, h: int = H, max_tentativas: int = 10):
    """Regra declarada: a ordem publicada é a de menor AIC (entre as válidas) que também
    ajusta de forma válida em TODAS as origens do backtest; se a primeira falhar em
    alguma origem, cai para a próxima do ranking de AIC. Devolve (linha, tentativas)."""
    y = pd.Series(y)
    ok = tab[tab["valido"].astype(bool) & tab["aic"].notna()].sort_values("aic")
    tentativas = []
    for _, linha in ok.head(max_tentativas).iterrows():
        ordem = [int(linha["p"]), int(linha["d"]), int(linha["q"])]
        sazonal = [int(linha["P"]), int(linha["D"]), int(linha["Q"]), PERIODO]
        falhou = None
        for origem, hist, _ in janelas(y, origens, h):
            try:
                ajustar(hist, ordem, sazonal)
            except ERROS_AJUSTE:
                falhou = str(pd.Timestamp(origem).date())
                break
        tentativas.append({"ordem": ordem, "sazonal": sazonal, "aic": float(linha["aic"]), "falhou_em": falhou})
        if falhou is None:
            return linha, tentativas
    raise ValueError(f"nenhuma das {len(tentativas)} melhores ordens ajusta em todas as origens")


def escolher(tab: pd.DataFrame) -> pd.Series:
    """Linha de menor AIC entre os ajustes válidos (convergidos e não degenerados)."""
    ok = tab[tab["valido"].astype(bool) & tab["aic"].notna()]
    if ok.empty:
        raise ValueError("nenhum ajuste válido na grade")
    return ok.loc[ok["aic"].idxmin()]


# ---------------------------------------------------------------- coeficientes e resíduos

def tabela_coef(res) -> pd.DataFrame:
    # com y em array, params/bse vêm sem índice: os nomes ficam em model.param_names
    nomes = list(res.params.index) if hasattr(res.params, "index") else list(res.model.param_names)
    valores, eps = np.asarray(res.params, dtype=float), np.asarray(res.bse, dtype=float)
    linhas = []
    for nome, valor, ep in zip(nomes, valores, eps):
        valor = float(valor)
        raiz = nome.startswith(("ar.", "ma."))
        linhas.append({"param": nome, "valor": valor, "ep": float(ep),
                       "perto_unidade": bool(raiz and abs(valor) > LIMIAR_UNIDADE)})
    return pd.DataFrame(linhas, columns=["param", "valor", "ep", "perto_unidade"])


def residuos_uteis(res, d: int, D: int = 1, m: int = PERIODO) -> pd.Series:
    """Resíduos sem o burn-in (max(loglikelihood_burn, m*D + d))."""
    descarte = max(int(res.loglikelihood_burn), m * D + d)
    return pd.Series(np.asarray(res.resid)[descarte:])


def ljungbox(resid, model_df: int, lags=LAGS_LB) -> pd.DataFrame:
    """Ljung-Box; p = NaN quando lag <= model_df (graus de liberdade não positivos)."""
    lb = acorr_ljungbox(np.asarray(resid), lags=lags, model_df=model_df, return_df=True)
    return pd.DataFrame({"lag": list(lags), "stat": lb["lb_stat"].to_numpy(),
                         "p": lb["lb_pvalue"].to_numpy()})


# ---------------------------------------------------------------- previsores (contrato do backtest)

def prever_sarima(y_hist, cov, datas_prev, serie, ordem, sazonal) -> np.ndarray:
    res = ajustar(y_hist, ordem, sazonal)
    return np.clip(np.asarray(res.forecast(len(datas_prev)), dtype=float), 0, None)


def prever_naive_sazonal(y_hist, cov, datas_prev, serie) -> np.ndarray:
    return np.asarray(baselines.naive_sazonal(y_hist, len(datas_prev), PERIODO), dtype=float)


# ---------------------------------------------------------------- estágio

def estagio(n_jobs: int) -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    figuras = RESULTADOS.parent / "figuras"
    treino, _ = carregar_split()
    cov = carregar_covariaveis()
    testes, aics, coefs, lbs, ordens = [], [], [], [], {}
    candidatos = {}

    for serie in SERIES:
        y = treino[serie]
        t = decidir_d(y)
        d = t["d"]
        testes.append({"series": serie, **t})
        figura_diferenciada(y, serie, d, salvar=str(figuras / f"dif_{serie}.png"))

        tab = grade(y, d=d, n_jobs=n_jobs)
        aics.append(tab.assign(series=serie)[["series", *COLUNAS_GRADE[:-1]]])
        melhor_aic = escolher(tab)
        venc, tentativas = ordem_backtestavel(y, tab)
        p, q, P, Q = (int(venc[c]) for c in ("p", "q", "P", "Q"))
        ordem, sazonal = [p, d, q], [P, 1, Q, PERIODO]
        ordens[serie] = {"ordem": ordem, "sazonal": sazonal, "aic": float(venc["aic"]),
                         "ordem_menor_aic": [int(melhor_aic[c]) for c in ("p", "d", "q", "P", "D", "Q")],
                         "tentativas": tentativas}

        res = ajustar(y, ordem, sazonal)
        coefs.append(tabela_coef(res).assign(series=serie))
        r = residuos_uteis(res, d)
        r.index = y.index[-len(r):]
        lbs.append(ljungbox(r, model_df=p + q + P + Q).assign(series=serie))
        figura_residuos(r, serie, salvar=str(figuras / f"residuos_sarima_{serie}.png"))
        candidatos[serie] = Candidato("sarima", "sarima", {"ordem": ordem, "sazonal": sazonal},
                                      prever_sarima)

    def gravar(lista, nome, cols):
        pd.concat(lista, ignore_index=True)[cols].to_csv(RESULTADOS / nome, index=False)

    pd.DataFrame(testes)[["series", "adf_stat", "adf_p", "kpss_stat", "kpss_p", "aviso", "veredito",
                          "d"]].to_csv(RESULTADOS / "sarima_testes.csv", index=False)
    gravar(aics, "sarima_aic.csv", ["series", "p", "d", "q", "P", "D", "Q", "aic", "convergiu", "valido",
                                    "motivo", "erro"])
    gravar(coefs, "sarima_coef.csv", ["series", "param", "valor", "ep", "perto_unidade"])
    gravar(lbs, "sarima_ljungbox.csv", ["series", "lag", "stat", "p"])
    (RESULTADOS / "sarima_ordens.json").write_text(json.dumps(ordens, indent=2))

    naive = Candidato("naive_sazonal", "naive_sazonal", {}, prever_naive_sazonal)
    arquivo = RESULTADOS / "backtest_sarima.csv"
    arquivo.unlink(missing_ok=True)  # a ordem pode mudar entre execuções; o cache é por nome
    for serie in SERIES:
        rodar([candidatos[serie], naive], treino, cov, [serie], arquivo, n_jobs=n_jobs)
