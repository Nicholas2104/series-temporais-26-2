import json

import numpy as np
import pandas as pd
import pytest

from src import arvore
from src.arvore import candidatos, prever_arvore, prever_config


@pytest.fixture(scope="module")
def cands():
    return candidatos()


def _dados(n=500):
    idx = pd.date_range("2014-01-01", periods=n + 28, freq="D")
    rng = np.random.default_rng(0)
    y = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(idx)) / 7) + rng.normal(0, 2, len(idx)), index=idx)
    cov = pd.DataFrame({"snap_CA": 0.0, "event_type_1": "", "event_type_2": "",
                        "preco_FOODS": 1.0 + 0.001 * np.arange(len(idx))}, index=idx)
    return y.iloc[:n], cov, y.index[n:]


def test_contagem_e_nomes_unicos(cands):
    assert len(cands) == (9 + 27 + 27 + 1) * 2 * 3 == 384
    assert len({c.nome for c in cands}) == 384
    assert {c.classe for c in cands} == {"arvore"}


def test_familias_e_padroes(cands):
    fam = {c.params["familia"] for c in cands}
    assert fam == {"dt", "rf", "gb"}
    padrao = [c for c in cands if c.params.get("padrao")]
    assert len(padrao) == 3 * 2 * 3  # dt, rf, gb x estrategias x janelas
    assert all(c.nome.endswith("_padrao") or "_padrao_" in c.nome for c in padrao)
    for f in ("dt", "rf", "gb"):
        assert any(c.params["familia"] == f for c in padrao)
    dt = next(c for c in padrao if c.params["familia"] == "dt")
    assert dt.params["max_depth"] is None and dt.params["min_samples_leaf"] == 1
    rf = next(c for c in padrao if c.params["familia"] == "rf")
    assert (rf.params["n_estimators"], rf.params["max_depth"], rf.params["min_samples_leaf"]) == (100, None, 1)
    gb = next(c for c in padrao if c.params["familia"] == "gb")
    assert "learning_rate" not in gb.params
    assert sum(c.params["familia"] == "gb" and c.params["estrategia"] == "direta" and c.params["janela"] == 365
               for c in cands) == 28
    assert any("jtudo" in c.nome for c in cands)
    assert "rf_direta_n300_d8_f5_j730" in {c.nome for c in cands}


def test_params_serializaveis(cands):
    for c in cands:
        json.dumps(c.params)


def test_fabrica_picklavel(cands):
    import pickle
    pickle.dumps(cands[0].prever)


@pytest.mark.parametrize("familia,hiper", [
    ("dt", {"max_depth": 4, "min_samples_leaf": 5}),
    ("rf", {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 5}),
    ("gb", {"n_estimators": 10, "max_depth": 2, "min_samples_leaf": 5, "learning_rate": 0.05}),
])
@pytest.mark.parametrize("estrategia", ["direta", "recursiva"])
def test_previsao_finita(familia, hiper, estrategia):
    y, cov, datas = _dados()
    p = prever_arvore(y, cov, datas, "FOODS", familia, estrategia, 365, **hiper)
    assert p.shape == (28,) and np.isfinite(p).all() and (p >= 0).all()


def test_prever_config_reproduz():
    y, cov, datas = _dados()
    params = {"familia": "rf", "estrategia": "direta", "janela": 365, "n_estimators": 10,
              "max_depth": 4, "min_samples_leaf": 5, "padrao": False}
    a = prever_arvore(y, cov, datas, "FOODS", **params)
    b = prever_config(params, y, cov, datas, "FOODS")
    np.testing.assert_array_equal(a, b)
