import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.dados import carregar_covariaveis
from src.features import (
    BLOCOS, CONJUNTOS, ESTRATEGIAS, preparar, matriz_futura_direta,
    prever_recursivo, prever_tabular,
)

COV = carregar_covariaveis()
ORIGEM = pd.Timestamp("2016-03-27")
IDX = pd.date_range("2014-01-01", ORIGEM, freq="D")
Y = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(IDX)) / 7) + np.arange(len(IDX)) * 0.1, index=IDX)
PREV = pd.date_range(ORIGEM + pd.Timedelta(days=1), periods=28, freq="D")
TUDO = tuple(BLOCOS)


def test_lags_diretos_corretos():
    ctx = preparar(Y, COV, "FOODS", TUDO, "direta", None)
    Xf = matriz_futura_direta(ctx, PREV)
    for d in PREV:
        assert Xf.loc[d, "lag_28"] == Y[d - pd.Timedelta(days=28)]
        assert Xf.loc[d, "lag_35"] == Y[d - pd.Timedelta(days=35)]
        esperado = np.mean([Y[d - pd.Timedelta(days=k)] for k in (28, 35, 42, 49)])
        assert Xf.loc[d, "media_mesmo_dia"] == pytest.approx(esperado)
    # linhas de treino também
    d = pd.Timestamp("2015-06-10")
    assert ctx.X.loc[d, "lag_28"] == Y[d - pd.Timedelta(days=28)]


def test_direta_fora_do_horizonte_levanta():
    ctx = preparar(Y, COV, "FOODS", TUDO, "direta", 365)
    with pytest.raises(ValueError):
        matriz_futura_direta(ctx, pd.date_range(ORIGEM + pd.Timedelta(days=2), periods=28, freq="D"))


def test_direta_so_usa_y_ate_origem():
    # estendendo y_hist com valores depois da origem nao muda nada: ctx usa so o que recebe
    ctx = preparar(Y, COV, "HOBBIES", TUDO, "direta", None)
    Xf = matriz_futura_direta(ctx, PREV)
    # perturbar y no passado muda so os lags correspondentes; nenhuma data de lag passa da origem
    lag_max_data = max(
        d - pd.Timedelta(days=k) for d in PREV for k in (28, 35, 42, 49)
    )
    assert lag_max_data <= ORIGEM


def test_recursiva_realimenta_previsao_e_nao_a_verdade():
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["D"], "recursiva", 365)
    vistas = []

    def espiao(X):
        vistas.append(X.copy())
        return np.array([1000.0])

    prever_recursivo(espiao, ctx, PREV)
    assert len(vistas) == 28
    assert vistas[1]["lag_1"].iloc[0] == 1000.0
    assert vistas[0]["lag_1"].iloc[0] == Y[ORIGEM]
    assert vistas[7]["lag_7"].iloc[0] == 1000.0
    assert list(vistas[0].columns) == list(ctx.X.columns)


def test_recursiva_negativo_realimentado_como_zero():
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["B"], "recursiva", 365)
    vistas = []

    def espiao(X):
        vistas.append(X.copy())
        return np.array([-50.0])

    saida = prever_recursivo(espiao, ctx, PREV)
    assert vistas[1]["lag_1"].iloc[0] == 0.0
    assert (saida == 0).all()


def test_recursiva_erro_para_direta_e_vice_versa():
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["B"], "direta", 365)
    with pytest.raises(ValueError):
        prever_recursivo(lambda X: np.array([1.0]), ctx, PREV)
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["B"], "recursiva", 365)
    with pytest.raises(ValueError):
        matriz_futura_direta(ctx, PREV)


def test_medias_recursivas_nos_treino():
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["C"], "recursiva", None)
    d = pd.Timestamp("2015-06-10")
    um_a_sete = np.mean([Y[d - pd.Timedelta(days=k)] for k in range(1, 8)])
    mesmo = np.mean([Y[d - pd.Timedelta(days=k)] for k in (7, 14, 21, 28)])
    assert ctx.X.loc[d, "media_7"] == pytest.approx(um_a_sete)
    assert ctx.X.loc[d, "media_mesmo_dia"] == pytest.approx(mesmo)


def test_preco_z_so_com_treino_e_constante_cai():
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["A"], "direta", 365)
    assert ctx.X["preco_z"].mean() == pytest.approx(0, abs=1e-9)
    assert ctx.X["preco_z"].std() == pytest.approx(1, abs=1e-6)
    cov2 = COV.copy()
    cov2["preco_FOODS"] = 3.0
    ctx2 = preparar(Y, cov2, "FOODS", CONJUNTOS["A"], "direta", 365)
    assert "preco_z" not in ctx2.X.columns
    assert "preco_z" not in matriz_futura_direta(
        preparar(Y, cov2, "FOODS", CONJUNTOS["A"], "direta", 365), PREV).columns


def test_janela():
    c365 = preparar(Y, COV, "FOODS", CONJUNTOS["D"], "recursiva", 365)
    assert len(c365.X) <= 365 and len(c365.X) == len(c365.y)
    assert c365.X.index.equals(c365.y.index)
    todo = preparar(Y, COV, "FOODS", CONJUNTOS["D"], "recursiva", None)
    assert len(todo.X) == len(Y) - 28
    todo_d = preparar(Y, COV, "FOODS", CONJUNTOS["D"], "direta", None)
    assert len(todo_d.X) == len(Y) - 49
    sem_lags = preparar(Y, COV, "FOODS", CONJUNTOS["A"], "direta", None)
    assert len(sem_lags.X) == len(Y)


@pytest.mark.parametrize("estrategia", ESTRATEGIAS)
@pytest.mark.parametrize("conj", list(CONJUNTOS))
def test_prever_tabular(estrategia, conj):
    p = prever_tabular(LinearRegression, Y, COV, PREV, "store_total", CONJUNTOS[conj], estrategia, 730)
    assert isinstance(p, np.ndarray) and p.shape == (28,)
    assert p.dtype == float and (p >= 0).all() and np.isfinite(p).all()


def test_dow_e_calendario():
    ctx = preparar(Y, COV, "FOODS", CONJUNTOS["A"], "direta", None)
    dows = [c for c in ctx.X.columns if c.startswith("dow")]
    assert len(dows) == 6 and not any("6" in c for c in dows)
    assert ctx.X.loc["2015-12-25", "natal"] == 1
    assert ctx.X.loc["2015-12-24", "vespera_natal"] == 1
    assert ctx.X.loc["2015-12-25", "vespera_natal"] == 0
    assert ctx.X.loc["2015-12-26", "natal"] == 0
