import warnings
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src import sarima
from src.diagnostico import figura_diferenciada, figura_residuos


def _integrar_sazonal(z, m=7, nivel=200.0):
    y = np.empty(len(z) + m)
    y[:m] = nivel
    for t in range(m, len(y)):
        y[t] = y[t - m] + z[t - m]
    return pd.Series(y, index=pd.date_range("2014-01-01", periods=len(y), freq="D"))


def _sarima_simulada(n=700, seed=3):
    """SARIMA(1,0,0)(0,1,1)7 simulada: w_t = 0,5 w_{t-1} + e_t - 0,6 e_{t-7}, y_t = y_{t-7} + w_t."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 7) * 5.0
    w = np.zeros(n)
    for t in range(n):
        w[t] = (0.5 * w[t - 1] if t else 0.0) + e[t + 7] - 0.6 * e[t]
    return _integrar_sazonal(w)


@pytest.mark.parametrize("p_adf,p_kpss,esperado", [(0.01, 0.10, 0), (0.50, 0.01, 1),
                                                   (0.01, 0.01, 0), (0.50, 0.10, 0)])
def test_regra_d(p_adf, p_kpss, esperado):
    assert sarima.regra_d(p_adf, p_kpss) == esperado


def test_decidir_d_ruido_branco_da_zero():
    rng = np.random.default_rng(0)
    y = _integrar_sazonal(rng.standard_normal(1000))
    r = sarima.decidir_d(y)
    assert r["d"] == 0
    assert {"adf_stat", "adf_p", "kpss_stat", "kpss_p", "aviso", "veredito", "d"} <= set(r)


def test_decidir_d_passeio_aleatorio_da_um():
    rng = np.random.default_rng(1)
    y = _integrar_sazonal(np.cumsum(rng.standard_normal(1000)))
    assert sarima.decidir_d(y)["d"] == 1


def test_grade_tabela_e_vencedor():
    y = _sarima_simulada()
    tab = sarima.grade(y, d=0, p_max=1, q_max=1, P_max=1, Q_max=1, n_jobs=1)
    assert list(tab.columns) == ["p", "d", "q", "P", "D", "Q", "aic", "convergiu", "valido", "motivo", "erro", "aviso"]
    assert len(tab) == 2 * 2 * 2 * 2
    assert tab[["p", "q", "P", "Q"]].drop_duplicates().shape[0] == 16
    assert (tab["d"] == 0).all() and (tab["D"] == 1).all()
    venc = sarima.escolher(tab)
    ok = tab[tab["valido"]]
    assert bool(venc["valido"])
    assert venc["aic"] == ok["aic"].min()


def test_escolher_exclui_nao_convergidos():
    tab = pd.DataFrame({"p": [0, 1], "d": 0, "q": 0, "P": 0, "D": 1, "Q": 0,
                        "aic": [1.0, 5.0], "convergiu": [False, True], "valido": [False, True],
                        "motivo": ["não convergiu", ""], "erro": "", "aviso": ""})
    assert sarima.escolher(tab)["p"] == 1


def test_tabela_coef_marca_perto_da_unidade():
    res = SimpleNamespace(
        params=pd.Series({"ar.L1": 0.97, "ma.L1": -0.5, "ma.S.L7": -0.96, "sigma2": 120.0}),
        bse=pd.Series({"ar.L1": 0.01, "ma.L1": 0.05, "ma.S.L7": 0.02, "sigma2": 5.0}))
    t = sarima.tabela_coef(res).set_index("param")
    assert list(sarima.tabela_coef(res).columns) == ["param", "valor", "ep", "perto_unidade"]
    assert t.loc["ar.L1", "perto_unidade"] and t.loc["ma.S.L7", "perto_unidade"]
    assert not t.loc["ma.L1", "perto_unidade"] and not t.loc["sigma2", "perto_unidade"]


def test_ljungbox_e_residuos():
    y = _sarima_simulada(n=500)
    res = sarima.ajustar(y, (1, 0, 0), (0, 1, 1, 7))
    r = sarima.residuos_uteis(res, d=0)
    assert len(r) == len(y) - max(res.loglikelihood_burn, 7)
    lb = sarima.ljungbox(r, model_df=2)
    assert list(lb.columns) == ["lag", "stat", "p"]
    assert list(lb["lag"]) == [14, 21, 28]
    assert lb["p"].notna().all()  # nenhum lag fica sem graus de liberdade


def test_prever_sarima_so_usa_historico_e_nao_negativo():
    y = _sarima_simulada(n=400)
    datas = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=28, freq="D")
    a = sarima.prever_sarima(y, None, datas, "s", (1, 0, 0), (0, 1, 1, 7))
    assert a.shape == (28,) and (a >= 0).all() and np.isfinite(a).all()
    # valores futuros (não passados) não podem influenciar: mesma previsão com o mesmo hist
    b = sarima.prever_sarima(y.copy(), None, datas, "s", (1, 0, 0), (0, 1, 1, 7))
    np.testing.assert_allclose(a, b)
    c = sarima.prever_sarima(y.iloc[:-14], None, datas[:7], "s", (1, 0, 0), (0, 1, 1, 7))
    assert len(c) == 7


def test_prever_sarima_nao_convergente_levanta(monkeypatch):
    monkeypatch.setattr(sarima, "_ajuste_bruto", lambda *a, **k: _res_falso(convergiu=False))
    y = _sarima_simulada(n=100)
    with pytest.raises(RuntimeError):
        sarima.prever_sarima(y, None, pd.date_range("2020-01-01", periods=3), "s", (1, 0, 0), (0, 1, 1, 7))


def test_prever_naive_sazonal():
    y = pd.Series(np.arange(30.0), index=pd.date_range("2020-01-01", periods=30))
    p = sarima.prever_naive_sazonal(y, None, pd.date_range("2020-01-31", periods=10), "s")
    np.testing.assert_allclose(p, np.resize(np.arange(23.0, 30.0), 10))


def test_figuras(tmp_path):
    y = _sarima_simulada(n=200)
    f1 = figura_diferenciada(y, "x", d=1, salvar=str(tmp_path / "a.png"))
    f2 = figura_diferenciada(y, "x", d=0, salvar=str(tmp_path / "b.png"))
    f3 = figura_residuos(np.random.default_rng(0).standard_normal(200), "x", salvar=str(tmp_path / "c.png"))
    assert len(f1.axes) == 6 and len(f2.axes) == 4
    assert (tmp_path / "a.png").exists() and (tmp_path / "c.png").exists()
    import matplotlib.pyplot as plt
    plt.close("all")


def test_tabela_coef_com_ajuste_real():
    # ajustar() recebe array: os nomes precisam vir de model.param_names
    y = _sarima_simulada(n=400)
    res = sarima.ajustar(y, (1, 0, 0), (0, 1, 1, 7))
    t = sarima.tabela_coef(res)
    assert list(t["param"]) == ["ar.L1", "ma.S.L7", "sigma2"]
    assert t["ep"].notna().all()


def _res_falso(llf=-1000.0, aic=2010.0, bse=(0.1, 0.2, 5.0), convergiu=True, params=(0.5, -0.3, 100.0)):
    return SimpleNamespace(mle_retvals={"converged": convergiu}, llf=llf, aic=aic,
                           bse=np.asarray(bse, dtype=float), params=np.asarray(params, dtype=float))


def test_problema_ajuste_detecta_degenerados():
    assert sarima.problema_ajuste(_res_falso()) == ""
    assert "convergiu" in sarima.problema_ajuste(_res_falso(convergiu=False))
    # log-verossimilhança exatamente 0 (AIC = 2k): otimizador quebrou
    assert sarima.problema_ajuste(_res_falso(llf=0.0, aic=16.0)) != ""
    assert sarima.problema_ajuste(_res_falso(bse=(0.1, np.nan, 5.0))) != ""
    assert sarima.problema_ajuste(_res_falso(bse=(0.1, -0.0, 5.0))) != ""


def test_escolher_ignora_invalidos_mesmo_com_aic_menor():
    tab = pd.DataFrame({"p": [0, 1], "d": 0, "q": 0, "P": 0, "D": 1, "Q": 0,
                        "aic": [16.0, 5000.0], "convergiu": [True, True], "valido": [False, True],
                        "motivo": ["erro-padrão não finito ou não positivo", ""], "erro": "", "aviso": ""})
    assert sarima.escolher(tab)["p"] == 1


def test_ajustar_rejeita_ajuste_degenerado(monkeypatch):
    monkeypatch.setattr(sarima, "_ajustar_com_retry", lambda y, o, s: _res_falso(llf=0.0, aic=16.0))
    with pytest.raises(RuntimeError):
        sarima.ajustar(np.zeros(100), (1, 0, 0), (0, 1, 1, 7))


def test_problema_ajuste_detecta_erro_padrao_relativo_degenerado():
    # sigma2 = 99493 com erro-padrão 6e-7 (relativo 1e-11): hessiana singular
    assert sarima.problema_ajuste(_res_falso(bse=(0.1, 0.2, 6e-7), params=(0.5, -0.3, 99493.0))) != ""


def test_escada_tenta_nelder_mead_quando_lbfgs_falha(monkeypatch):
    chamadas = []

    def falso(y, ordem, sazonal, maxiter, metodo="lbfgs", inicio=None):
        chamadas.append((metodo, maxiter, inicio is not None))
        if metodo == "lbfgs" and inicio is None:
            if maxiter == 200:
                raise np.linalg.LinAlgError("LU decomposition error.")
            return _res_falso(convergiu=False)
        return _res_falso()

    monkeypatch.setattr(sarima, "_ajuste_bruto", falso)
    res = sarima.ajustar(np.zeros(50), (1, 0, 0), (0, 1, 1, 7))
    assert sarima.problema_ajuste(res) == ""
    assert [c[0] for c in chamadas] == ["lbfgs", "lbfgs", "nm"]


def test_escada_esgotada_levanta(monkeypatch):
    monkeypatch.setattr(sarima, "_ajuste_bruto", lambda *a, **k: _res_falso(convergiu=False))
    with pytest.raises(RuntimeError):
        sarima.ajustar(np.zeros(50), (1, 0, 0), (0, 1, 1, 7))


def test_ordem_backtestavel_cai_para_a_proxima_ordem(monkeypatch):
    y = pd.Series(np.arange(900.0), index=pd.date_range("2013-09-01", periods=900, freq="D"))
    origens = pd.DatetimeIndex([y.index[-60], y.index[-30]])
    tab = pd.DataFrame({"p": [2, 1, 0], "d": 0, "q": 0, "P": 0, "D": 1, "Q": 1,
                        "aic": [10.0, 20.0, 30.0], "convergiu": True, "valido": True,
                        "motivo": "", "erro": "", "aviso": ""})

    def falso(y_, ordem, sazonal):
        if ordem[0] == 2 and y_.index[-1] == origens[1]:
            raise RuntimeError("não convergiu")
        return _res_falso()

    monkeypatch.setattr(sarima, "ajustar", falso)
    linha, tentativas = sarima.ordem_backtestavel(y, tab, origens=origens, h=28)
    assert int(linha["p"]) == 1
    assert tentativas[0]["falhou_em"] == str(origens[1].date()) and tentativas[1]["falhou_em"] is None
