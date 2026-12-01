import json

import numpy as np
import pandas as pd
import pytest

from src import rede
from src.dados import carregar_covariaveis

COV = carregar_covariaveis()
ORIGEM = pd.Timestamp("2016-03-27")
IDX = pd.date_range(ORIGEM - pd.Timedelta(days=239), ORIGEM, freq="D")
_RNG = np.random.default_rng(0)
Y = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(IDX)) / 7) + _RNG.normal(0, 2, len(IDX)), index=IDX)
PREV = pd.date_range(ORIGEM + pd.Timedelta(days=1), periods=28, freq="D")
RAPIDO = {"epocas": (1, 2), "sementes": (0,)}

FAMILIAS = {
    "mlp_direta": dict(modelo="mlp", estrategia="direta", hidden=[16], alpha=1.0, janela=None),
    "mlp_recursiva": dict(modelo="mlp", estrategia="recursiva", hidden=[32, 16], alpha=0.1, janela=None),
    "lstm": dict(modelo="seq", celula="lstm", hidden=16, wd=1e-4, janela=None),
    "gru": dict(modelo="seq", celula="gru", hidden=16, wd=1e-3, janela=None),
}


@pytest.mark.parametrize("familia", FAMILIAS)
def test_familia_devolve_snapshots_validos(familia):
    saida = rede.prever_rede(Y, COV, PREV, "FOODS", **FAMILIAS[familia], **RAPIDO)
    assert set(saida) == {"ep1", "ep2"}
    for yhat in saida.values():
        assert yhat.shape == (28,)
        assert np.isfinite(yhat).all()
        assert (yhat >= 0).all()


def test_epocas_padrao_sao_50_100_200():
    assert rede.EPOCAS == (50, 100, 200)


@pytest.mark.parametrize("familia", FAMILIAS)
def test_snapshot_igual_a_treino_interrompido(familia):
    longo = rede.prever_rede(Y, COV, PREV, "FOODS", **FAMILIAS[familia], epocas=(2, 3), sementes=(1,))
    curto = rede.prever_rede(Y, COV, PREV, "FOODS", **FAMILIAS[familia], epocas=(2,), sementes=(1,))
    np.testing.assert_allclose(longo["ep2"], curto["ep2"], rtol=1e-6)
    assert not np.allclose(longo["ep2"], longo["ep3"])


def test_media_entre_sementes():
    p = FAMILIAS["gru"]
    s0 = rede.prever_rede(Y, COV, PREV, "FOODS", **p, epocas=(1,), sementes=(0,))["ep1"]
    s1 = rede.prever_rede(Y, COV, PREV, "FOODS", **p, epocas=(1,), sementes=(1,))["ep1"]
    ambos = rede.prever_rede(Y, COV, PREV, "FOODS", **p, epocas=(1,), sementes=(0, 1))["ep1"]
    np.testing.assert_allclose(ambos, np.clip((s0 + s1) / 2, 0, None), rtol=1e-6)


def test_ancoras_nunca_passam_da_origem():
    n, janela = 500, 100
    ancoras = rede._ancoras(n, janela)
    assert ancoras.min() - rede.LOOKBACK + 1 >= 0  # entrada inteira dentro de y_hist
    assert ancoras.max() + rede.H == n - 1  # último alvo é exatamente a origem
    assert ancoras.min() + 1 == n - janela  # alvos dentro dos últimos `janela` dias
    tudo = rede._ancoras(n, None)
    assert tudo.min() == rede.LOOKBACK - 1 and tudo.max() == n - 1 - rede.H


def test_seq_ignora_y_fora_da_janela_e_do_lookback():
    # janela=100: alvos nos últimos 100 dias, entradas recuam no máximo LOOKBACK-1 dias
    # antes da primeira âncora; y anterior a isso não pode influenciar o modelo
    p = dict(FAMILIAS["lstm"], janela=100)
    base = rede.prever_rede(Y, COV, PREV, "FOODS", **p, **RAPIDO)
    corte = len(Y) - 100 - rede.LOOKBACK
    y_mexido = Y.copy()
    y_mexido.iloc[:corte] = 1e6
    mexido = rede.prever_rede(y_mexido, COV, PREV, "FOODS", **p, **RAPIDO)
    for k in base:
        np.testing.assert_array_equal(base[k], mexido[k])
    # sanidade: mexer num dia-alvo dentro da janela muda a previsão
    y_mexido.iloc[len(Y) - 100] = 1e6
    outro = rede.prever_rede(y_mexido, COV, PREV, "FOODS", **p, **RAPIDO)
    assert not np.array_equal(base["ep2"], outro["ep2"])


def test_seq_deterministico():
    # mesma entrada -> mesma saída (sementes fixas, embaralhamento com gerador próprio)
    p = FAMILIAS["gru"]
    a = rede.prever_rede(Y, COV, PREV, "FOODS", **p, **RAPIDO)
    b = rede.prever_rede(Y.copy(), COV, PREV, "FOODS", **p, **RAPIDO)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_candidatos_grade_completa():
    cands = rede.candidatos()
    assert len(cands) == 96
    assert len({c.nome for c in cands}) == 96
    assert all(c.classe == "rede" for c in cands)
    assert sum(c.params["modelo"] == "mlp" for c in cands) == 72
    assert sum(c.params["modelo"] == "seq" for c in cands) == 24
    for c in cands:
        json.dumps(c.params)


def test_prever_config_usa_variante():
    p = dict(FAMILIAS["mlp_direta"], variante="ep2")
    via_config = rede.prever_config(p, Y, COV, PREV, "FOODS", sementes=(0,))
    via_dict = rede.prever_rede(Y, COV, PREV, "FOODS", **FAMILIAS["mlp_direta"], **RAPIDO)["ep2"]
    np.testing.assert_allclose(via_config, via_dict, rtol=1e-6)
