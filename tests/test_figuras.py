import json

import numpy as np
import pandas as pd
import pytest

from src import figuras


def _resumo(linhas):
    """linhas: (classe, serie, candidato, params, media, ep, completo)."""
    return pd.DataFrame(
        [{"classe": c, "series": s, "candidato": n, "params": json.dumps(p, sort_keys=True),
          "media": m, "ep": e, "n_origens": 8, "n_erros": 0, "completo": ok}
         for c, s, n, p, m, e, ok in linhas])


# ---------------------------------------------------------------- top_por_serie

def test_top_por_serie_ordena_por_media_e_corta_em_k():
    res = _resumo([("arvore", "FOODS", f"c{i}", {}, m, 0.1, True)
                   for i, m in enumerate([0.9, 0.5, 0.7, 0.6])])
    top = figuras.top_por_serie(res, k=2)
    assert list(top["candidato"]) == ["c1", "c3"]
    assert list(top["posto"]) == [1, 2]


def test_top_por_serie_separa_series_e_ignora_incompletos():
    res = _resumo([("linear", "FOODS", "a", {}, 0.5, 0.1, True),
                   ("linear", "FOODS", "b", {}, 0.1, 0.1, False),
                   ("linear", "HOBBIES", "c", {}, 0.9, 0.1, True)])
    top = figuras.top_por_serie(res, k=5)
    assert set(zip(top["series"], top["candidato"])) == {("FOODS", "a"), ("HOBBIES", "c")}


def test_top_por_serie_filtra_classe():
    res = _resumo([("linear", "FOODS", "a", {}, 0.5, 0.1, True),
                   ("arvore", "FOODS", "b", {}, 0.1, 0.1, True)])
    assert list(figuras.top_por_serie(res, classe="linear")["candidato"]) == ["a"]


# ---------------------------------------------------------------- expandir_params / grupos

def test_expandir_params_deriva_conjunto_arquitetura_e_epocas():
    res = _resumo([
        ("linear", "FOODS", "ols_direta_B_j365", {"modelo": "ols", "estrategia": "direta", "janela": 365}, 1, .1, True),
        ("rede", "FOODS", "gru_h16_wd0.001_jtudo|ep50",
         {"modelo": "seq", "celula": "gru", "janela": None, "variante": "ep50"}, 1, .1, True),
    ])
    ex = figuras.expandir_params(res)
    assert ex.loc[0, "conjunto"] == "B"
    assert ex.loc[0, "janela"] == "365"
    assert ex.loc[1, "janela"] == "tudo"
    assert ex.loc[1, "arquitetura"] == "gru"
    assert ex.loc[1, "epocas"] == 50


def test_melhor_por_grupo_fica_com_o_minimo_de_cada_grupo():
    res = _resumo([
        ("arvore", "FOODS", "rf1", {"familia": "rf", "estrategia": "direta"}, 0.8, .1, True),
        ("arvore", "FOODS", "rf2", {"familia": "rf", "estrategia": "direta"}, 0.6, .1, True),
        ("arvore", "FOODS", "gb1", {"familia": "gb", "estrategia": "direta"}, 0.7, .1, True),
    ])
    m = figuras.melhor_por_grupo(res, ["familia", "estrategia"])
    assert dict(zip(m["familia"], m["candidato"])) == {"rf": "rf2", "gb": "gb1"}


def test_perfil_hiper_mostra_melhor_media_por_valor():
    res = _resumo([
        ("arvore", "FOODS", f"gb{d}{n}", {"familia": "gb", "max_depth": d, "n_estimators": n}, m, .1, True)
        for d, n, m in [(2, 100, 0.9), (2, 300, 0.8), (5, 100, 0.6), (9, 100, 0.7)]
    ] + [("arvore", "FOODS", "gbpad", {"familia": "gb", "padrao": True}, 0.1, .1, True)])
    perfil = figuras.perfil_hiper(res, "gb", "max_depth")
    assert perfil.loc["FOODS"].tolist() == [0.8, 0.6, 0.7]
    assert list(perfil.columns) == ["2", "5", "9"]


# ---------------------------------------------------------------- perdas para a referência

def _metricas():
    linhas = []
    for serie, valores in {"FOODS": {"naive_sazonal": 1.0, "sarima": 0.8, "linear": 1.2},
                           "HOBBIES": {"naive_sazonal": 1.0, "sarima": 0.9, "linear": 0.7}}.items():
        for modelo, v in valores.items():
            linhas.append({"series": serie, "modelo": modelo, "mae": v, "rmse": v, "mase": v})
    return pd.DataFrame(linhas)


def test_perdas_para_naive_lista_serie_modelo_e_metrica():
    m = _metricas()
    m.loc[(m.series == "HOBBIES") & (m.modelo == "sarima"), "rmse"] = 1.5
    perdas = figuras.perdas_para_naive(m)
    assert set(zip(perdas["series"], perdas["modelo"], perdas["metrica"])) == {
        ("FOODS", "linear", "mae"), ("FOODS", "linear", "rmse"), ("FOODS", "linear", "mase"),
        ("HOBBIES", "sarima", "rmse")}
    assert (perdas["valor"] > perdas["referencia"]).all()


def test_perdas_para_naive_vazio_quando_ninguem_perde():
    m = _metricas()
    m = m[m.modelo != "linear"]
    assert figuras.perdas_para_naive(m).empty


def test_perdas_para_outra_referencia():
    perdas = figuras.perdas_para(_metricas(), "sarima", modelos=("linear",))
    assert set(perdas["series"]) == {"FOODS"}


# ---------------------------------------------------------------- conferir_numeros

def test_conferir_numeros_aceita_valor_dentro_do_arredondamento():
    figuras.conferir_numeros({"adf": ("-19,24", lambda: -19.2396), "p": ("0.05", lambda: 0.0549)})


def test_conferir_numeros_falha_fora_do_arredondamento():
    with pytest.raises(AssertionError, match="adf"):
        figuras.conferir_numeros({"adf": ("-19,25", lambda: -19.2396)})


def test_conferir_numeros_compara_texto_exato():
    figuras.conferir_numeros({"ordem": ("(3,0,3)(1,1,1)7", lambda: "(3,0,3)(1,1,1)7")})
    with pytest.raises(AssertionError, match="ordem"):
        figuras.conferir_numeros({"ordem": ("(3,0,3)(1,1,1)7", lambda: "(2,0,2)(1,1,2)7")})


def test_conferir_numeros_reporta_todas_as_divergencias():
    with pytest.raises(AssertionError) as e:
        figuras.conferir_numeros({"a": ("1,0", lambda: 2.0), "b": ("3", lambda: 4)})
    assert "a" in str(e.value) and "b" in str(e.value)


# ---------------------------------------------------------------- raízes dos polinômios

def test_raizes_sarima_acusa_raiz_unitaria_no_ma_sazonal():
    # 1 - 1.66 z + 0.66 z^2 = (1 - z)(1 - 0.66 z): uma raiz exatamente no círculo unitário
    coef = pd.DataFrame({"series": ["X"] * 2, "param": ["ma.S.L7", "ma.S.L14"],
                         "valor": [-1.66, 0.66]})
    r = figuras.raizes_sarima(coef)
    linha = r[(r.series == "X") & (r.polinomio == "MA sazonal")].iloc[0]
    assert linha["menor_modulo"] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------- AIC

def test_resumo_aic_conta_validos_e_motivos():
    aic = pd.DataFrame({"series": ["A"] * 3, "aic": [1.0, 2.0, np.nan],
                        "valido": [True, False, False],
                        "motivo": [np.nan, "não convergiu", np.nan],
                        "erro": [np.nan, np.nan, "ValueError: x"]})
    r = figuras.resumo_aic(aic).set_index("series")
    assert r.loc["A", "ajustes"] == 3
    assert r.loc["A", "validos"] == 1
    assert r.loc["A", "não convergiu"] == 1
    assert r.loc["A", "erro numérico"] == 1


def test_perfil_hiper_mantem_profundidade_sem_limite_e_ponto_da_grade_igual_ao_padrao():
    res = _resumo([
        ("arvore", "FOODS", "rf4", {"familia": "rf", "max_depth": 4}, 0.9, .1, True),
        ("arvore", "FOODS", "rfN", {"familia": "rf", "max_depth": None, "padrao": True}, 0.5, .1, True),
    ])
    perfil = figuras.perfil_hiper(res, "rf", "max_depth")
    assert list(perfil.columns) == ["4", "None"]
    assert perfil.loc["FOODS", "None"] == 0.5
