import json

import numpy as np
import pandas as pd
import pytest

from src import backtest, linear
from src.config import ORIGENS
from src.dados import carregar_covariaveis
from src.linear import candidatos_base, prever_config, prever_linear


@pytest.fixture(scope="module")
def cands():
    return candidatos_base()


def _dados(n=450):
    idx = pd.date_range("2014-01-01", periods=n + 28, freq="D")
    rng = np.random.default_rng(0)
    y = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(idx)) / 7) + rng.normal(0, 2, len(idx)), index=idx)
    cov = pd.DataFrame({"snap_CA": (idx.day <= 10).astype(float), "event_type_1": "", "event_type_2": "",
                        "preco_FOODS": 1.0 + 0.001 * np.arange(len(idx))}, index=idx)
    return y.iloc[:n], cov, y.index[n:]


def test_contagem_e_nomes_unicos(cands):
    assert len(cands) == 24 + 156
    assert len({c.nome for c in cands}) == 180
    assert {c.classe for c in cands} == {"linear"}
    modelos = [c.params["modelo"] for c in cands]
    assert modelos.count("ols") == 24 and modelos.count("ridge") == 78 and modelos.count("lasso") == 78
    assert "ols_direta_D_j730" in {c.nome for c in cands}
    assert "ols_recursiva_A_jtudo" in {c.nome for c in cands}
    assert "lasso_recursiva_a0.1_j365" in {c.nome for c in cands}
    json.dumps([c.params for c in cands])  # serializável


@pytest.mark.parametrize("params", [
    {"modelo": "ols", "estrategia": "direta", "janela": 365, "blocos": ["dow", "snap", "lags"]},
    {"modelo": "ols", "estrategia": "recursiva", "janela": None, "blocos": ["dow", "lags", "medias_lag"]},
    {"modelo": "ridge", "estrategia": "direta", "janela": 365, "alpha": 1.0},
    {"modelo": "lasso", "estrategia": "recursiva", "janela": 365, "alpha": 0.1},
])
def test_modelos_devolvem_28_valores_validos(params):
    y, cov, datas = _dados()
    p = prever_linear(y, cov, datas, "FOODS", **params)
    assert p.shape == (28,) and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(prever_config(params, y, cov, datas, "FOODS"), p)


def test_sarimax_ordem_pequena(tmp_path, monkeypatch):
    arq = tmp_path / "ordens.json"
    ordem = {"ordem": [1, 0, 0], "sazonal": [0, 1, 1, 7]}
    arq.write_text(json.dumps({s: ordem for s in ("store_total", "FOODS", "HOBBIES")}))
    monkeypatch.setattr(linear, "ARQUIVO_ORDENS", arq)
    y, cov, datas = _dados(400)
    c = linear.candidatos_sarimax()["FOODS"]
    assert c.nome == "sarimax" and c.params["ordem"] == [1, 0, 0]
    p = c.prever(y, cov, datas, "FOODS", **c.params)
    assert p.shape == (28,) and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(prever_config(c.params, y, cov, datas, "FOODS"), p)


def test_sarimax_sem_arquivo(tmp_path, monkeypatch):
    monkeypatch.setattr(linear, "ARQUIVO_ORDENS", tmp_path / "nao_existe.json")
    with pytest.raises(FileNotFoundError, match="selecao.py sarima"):
        linear.candidatos_sarimax()


def test_stepwise_adiciona_snap_primeiro(tmp_path, monkeypatch):
    # backtest com só 2 origens (ORIGENS monkeypatchado) para ficar leve
    monkeypatch.setattr(backtest, "ORIGENS", ORIGENS[-2:])
    cov = carregar_covariaveis()
    idx = pd.date_range("2014-06-01", "2016-03-27", freq="D")
    rng = np.random.default_rng(1)
    y = pd.Series(300 + 40 * np.sin(2 * np.pi * np.arange(len(idx)) / 7)
                  + 800 * cov["snap_CA"].reindex(idx).fillna(0).to_numpy() + rng.normal(0, 5, len(idx)), index=idx)
    treino = pd.DataFrame({"FOODS": y})
    linhas = linear.stepwise("FOODS", treino, cov, tmp_path / "bt.csv", "direta", None, n_jobs=1)
    assert linhas[0]["bloco_adicionado"] == "dow" and linhas[0]["passo"] == 0
    assert linhas[1]["bloco_adicionado"] == "snap"
    assert linhas[1]["media"] < linhas[0]["media"]
    medias = [l["media"] for l in linhas]
    assert medias == sorted(medias, reverse=True)
    df = pd.read_csv(tmp_path / "bt.csv")
    assert "ols_direta_jtudo_[dow+snap]" in set(df["candidato"])


def test_stepwise_com_cache_de_outra_serie(tmp_path, monkeypatch):
    # o cache guarda todas as séries; o mesmo nome de candidato aparece em várias
    monkeypatch.setattr(backtest, "ORIGENS", ORIGENS[-2:])
    cov = carregar_covariaveis()
    idx = pd.date_range("2014-06-01", "2016-03-27", freq="D")
    rng = np.random.default_rng(2)
    base = 300 + 40 * np.sin(2 * np.pi * np.arange(len(idx)) / 7)
    treino = pd.DataFrame({"FOODS": base + rng.normal(0, 5, len(idx)),
                           "HOBBIES": base / 3 + rng.normal(0, 5, len(idx))}, index=idx)
    arquivo = tmp_path / "bt.csv"
    linear.stepwise("FOODS", treino, cov, arquivo, "direta", 365, n_jobs=1)
    linhas = linear.stepwise("HOBBIES", treino, cov, arquivo, "direta", 365, n_jobs=1)
    assert linhas[0]["series"] == "HOBBIES" and np.isfinite(linhas[0]["media"])


def test_subconjuntos_cobrem_todas_as_combinacoes():
    subs = linear.subconjuntos()
    assert len(subs) == 2 ** len(linear.BLOCOS) - 1 == 255
    assert len(set(subs)) == 255 and all(len(s) >= 1 for s in subs)


def test_melhor_subconjunto_acha_snap_e_reusa_o_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "ORIGENS", ORIGENS[-2:])
    # grade reduzida a 3 blocos para o teste ficar leve
    monkeypatch.setattr(linear, "BLOCOS_SUBSET", ("dow", "snap", "fourier"))
    cov = carregar_covariaveis()
    idx = pd.date_range("2014-06-01", "2016-03-27", freq="D")
    rng = np.random.default_rng(3)
    y = pd.Series(300 + 40 * np.sin(2 * np.pi * np.arange(len(idx)) / 7)
                  + 800 * cov["snap_CA"].reindex(idx).fillna(0).to_numpy() + rng.normal(0, 5, len(idx)), index=idx)
    treino = pd.DataFrame({"FOODS": y})
    arquivo = tmp_path / "bt.csv"
    linear.stepwise("FOODS", treino, cov, arquivo, "direta", None, n_jobs=1)
    tab = linear.melhor_subconjunto("FOODS", treino, cov, arquivo, "direta", None, n_jobs=1)
    assert len(tab) == 7 and list(tab.columns) == ["series", "blocos", "n_blocos", "media", "ep"]
    assert "snap" in tab.iloc[0]["blocos"] and tab["media"].is_monotonic_increasing
    df = pd.read_csv(arquivo)
    # os subconjuntos que o stepwise já tinha avaliado não são recalculados
    assert not df.duplicated(["candidato", "series", "origem"]).any()
