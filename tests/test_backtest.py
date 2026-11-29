import numpy as np
import pandas as pd
import pytest

from src.backtest import Candidato, janelas, rodar, resumo, vencedor
from src.config import H, ORIGENS

DATAS = pd.date_range("2013-03-28", "2016-03-27", freq="D")
_RNG = np.random.default_rng(0)
Y = pd.Series(100 + 10 * np.sin(2 * np.pi * np.arange(len(DATAS)) / 7) + _RNG.normal(0, 1, len(DATAS)), index=DATAS)
TREINO = pd.DataFrame({"A": Y, "B": Y * 2})
COV = pd.DataFrame(index=DATAS)

VISTO = []  # espião (usar apenas com n_jobs=1)
CHAMADAS = []


def prev_espiao(y_hist, cov, datas_prev, serie, **params):
    VISTO.append((y_hist.index.max(), datas_prev[0], datas_prev[-1], len(datas_prev)))
    return np.zeros(len(datas_prev))


def prev_ingenuo(y_hist, cov, datas_prev, serie, **params):
    CHAMADAS.append(serie)
    return np.repeat(y_hist.iloc[-7:].to_numpy(), 4)


def prev_dict(y_hist, cov, datas_prev, serie, **params):
    base = prev_ingenuo(y_hist, cov, datas_prev, serie)
    return {"50": base, "100": base + 1}


def prev_erro(y_hist, cov, datas_prev, serie, **params):
    raise ValueError("falhou de propósito")


def prev_curto(y_hist, cov, datas_prev, serie, **params):
    return np.zeros(3)


def prev_nan(y_hist, cov, datas_prev, serie, **params):
    return np.full(len(datas_prev), np.nan)


def cand(f, nome="c", classe="k", **params):
    return Candidato(classe=classe, nome=nome, params=params, prever=f)


def test_origens():
    assert len(ORIGENS) == 8
    assert (ORIGENS[1:] - ORIGENS[:-1] == pd.Timedelta(days=14)).all()
    assert ORIGENS[0] == pd.Timestamp("2015-11-22")
    assert ORIGENS[-1] + pd.Timedelta(days=H) == pd.Timestamp("2016-03-27")


def test_janelas_formato():
    js = list(janelas(Y))
    assert len(js) == 8
    for o, hist, fut in js:
        assert hist.index.max() == o and len(fut) == H
        assert fut.index[0] == o + pd.Timedelta(days=1)


def test_sem_vazamento(tmp_path):
    VISTO.clear()
    rodar([cand(prev_espiao)], TREINO, COV, ["A"], tmp_path / "r.csv", n_jobs=1)
    assert len(VISTO) == 8
    for (ult, ini, fim, n), o in zip(VISTO, ORIGENS):
        assert ult == o
        assert ini == o + pd.Timedelta(days=1)
        assert fim == o + pd.Timedelta(days=H)
        assert n == H


def test_colunas_e_retorno(tmp_path):
    df = rodar([cand(prev_ingenuo, x=1)], TREINO, COV, ["A", "B"], tmp_path / "r.csv")
    assert list(df.columns) == ["classe", "series", "candidato", "params", "origem", "mase", "erro"]
    assert len(df) == 16 and (df["erro"] == "").all()
    assert df["origem"].iloc[0] == "2015-11-22"
    assert df["params"].iloc[0] == '{"x": 1}'


def test_dict_variantes(tmp_path):
    df = rodar([cand(prev_dict, nome="rede")], TREINO, COV, ["A"], tmp_path / "r.csv")
    assert set(df["candidato"]) == {"rede|50", "rede|100"}
    assert '"variante": "50"' in df[df["candidato"] == "rede|50"]["params"].iloc[0]
    assert len(df) == 16


def test_cache(tmp_path):
    arq = tmp_path / "r.csv"
    CHAMADAS.clear()
    rodar([cand(prev_dict, nome="rede")], TREINO, COV, ["A"], arq)
    assert len(CHAMADAS) == 8
    CHAMADAS.clear()
    df = rodar([cand(prev_dict, nome="rede")], TREINO, COV, ["A"], arq)
    assert CHAMADAS == [] and len(df) == 16
    df = rodar([cand(prev_dict, nome="rede")], TREINO, COV, ["A", "B"], arq)
    assert CHAMADAS == ["B"] * 8 and len(df) == 32
    assert len(pd.read_csv(arq)) == 32


def test_erro_vira_linha(tmp_path):
    df = rodar([cand(prev_erro, nome="ruim"), cand(prev_ingenuo, nome="bom")], TREINO, COV, ["A"], tmp_path / "r.csv")
    ruim = df[df["candidato"] == "ruim"]
    assert ruim["mase"].isna().all() and (ruim["erro"] == "falhou de propósito").all()
    assert df[df["candidato"] == "bom"]["mase"].notna().all()


@pytest.mark.parametrize("f", [prev_curto, prev_nan])
def test_saida_invalida_vira_erro(tmp_path, f):
    df = rodar([cand(f)], TREINO, COV, ["A"], tmp_path / "r.csv")
    assert df["mase"].isna().all() and (df["erro"] != "").all()


def test_paralelo(tmp_path):
    df = rodar([cand(prev_ingenuo, nome="a"), cand(prev_erro, nome="b")], TREINO, COV, ["A", "B"], tmp_path / "r.csv", n_jobs=2)
    assert len(df) == 32


def _res(linhas):
    return pd.DataFrame(linhas, columns=["classe", "series", "candidato", "params", "media", "ep", "n_origens", "n_erros", "completo"])


def test_resumo(tmp_path):
    df = rodar([cand(prev_ingenuo, nome="a"), cand(prev_erro, nome="b")], TREINO, COV, ["A"], tmp_path / "r.csv")
    r = resumo(df).set_index("candidato")
    assert r.loc["a", "n_origens"] == 8 and r.loc["a", "completo"]
    assert r.loc["b", "n_erros"] == 8 and not r.loc["b", "completo"]


def test_vencedor():
    res = _res([
        ["k", "A", "x", '{"p": 1}', 1.0, 0.1, 8, 0, True],
        ["k", "A", "y", "{}", 1.05, 0.1, 8, 0, True],
        ["j", "A", "z", "{}", 0.5, 0.1, 8, 3, False],
        ["j", "B", "w", "{}", 2.0, 0.1, 8, 0, True],
    ])
    v = vencedor(res, "A")
    assert v["candidato"] == "x" and v["params"] == {"p": 1} and v["segundo"] == "y" and v["empate"]
    assert vencedor(res, "A", classe="j" if False else "k")["classe"] == "k"
    b = vencedor(res, "B")
    assert b["segundo"] is None and b["media_segundo"] is None and not b["empate"]
    res.loc[1, "media"] = 1.5
    assert not vencedor(res, "A")["empate"]


def test_vencedor_sem_completo():
    res = _res([["k", "A", "x", "{}", 1.0, 0.1, 8, 1, False]])
    with pytest.raises(ValueError):
        vencedor(res, "A")
    with pytest.raises(ValueError):
        vencedor(res, "A", classe="outra")
