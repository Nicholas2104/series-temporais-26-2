import json

import numpy as np
import pandas as pd
import pytest

import main as pipeline
from src import rede
from src.features import CONJUNTOS
from src.dados import SERIES, carregar_split
from src.metricas import escala_mase

MODELOS = ["media", "naive", "naive_sazonal", "drift", "sarima", "linear", "arvore", "rede"]

ESCOLHA = {
    "sarima": {"params": {"ordem": [1, 0, 0], "sazonal": [0, 1, 1, 7]}},
    "linear": {"params": {"modelo": "ols", "estrategia": "direta", "janela": 365,
                          "blocos": list(CONJUNTOS["A"])}},
    "arvore": {"params": {"familia": "dt", "estrategia": "direta", "janela": 365,
                          "max_depth": 4, "min_samples_leaf": 5}},
    "rede": {"params": {"modelo": "mlp", "estrategia": "direta", "hidden": [8], "alpha": 1.0,
                        "janela": 365, "variante": "ep2"}},
}


@pytest.fixture(scope="module")
def publicado(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("main")
    caminho = tmp / "escolhas.json"
    caminho.write_text(json.dumps({s: ESCOLHA for s in SERIES}))
    mp = pytest.MonkeyPatch()
    mp.setattr(rede, "SEMENTES", (0,))  # rede barata: 1 semente, 2 épocas
    try:
        pipeline.main(escolhas=caminho, saida=tmp, figuras=tmp / "fig")
    finally:
        mp.undo()
    return tmp


def test_colunas_e_cobertura(publicado):
    prev = pd.read_csv(publicado / "previsoes_validacao.csv", parse_dates=["date"])
    met = pd.read_csv(publicado / "metricas.csv")
    assert list(prev.columns) == ["date", "series", "modelo", "yhat"]
    assert list(met.columns) == ["series", "modelo", "mae", "rmse", "mase"]
    assert list(met["modelo"].unique()) == MODELOS
    assert len(met) == 8 * 3
    assert set(met["series"]) == set(SERIES)
    datas = pd.date_range("2016-03-28", "2016-04-24")
    for (_, _), g in prev.groupby(["series", "modelo"]):
        assert list(g["date"]) == list(datas)
    assert len(prev) == 28 * 24
    assert np.isfinite(prev["yhat"]).all()


def test_metricas_conferem_com_yhat(publicado):
    treino, val = carregar_split()
    prev = pd.read_csv(publicado / "previsoes_validacao.csv", parse_dates=["date"])
    met = pd.read_csv(publicado / "metricas.csv").set_index(["series", "modelo"])
    for (s, m), g in prev.groupby(["series", "modelo"]):
        erro = g.set_index("date")["yhat"] - val[s]
        mae = erro.abs().mean()
        assert met.loc[(s, m), "mae"] == pytest.approx(mae)
        assert met.loc[(s, m), "rmse"] == pytest.approx(np.sqrt((erro ** 2).mean()))
        assert met.loc[(s, m), "mase"] == pytest.approx(mae / escala_mase(treino[s]))


def test_figuras_de_diagnostico(publicado):
    for s in SERIES:
        assert (publicado / "fig" / f"diagnostico_{s}.png").exists()


def test_escolhas_ausente_orienta_rodar_selecao(tmp_path):
    with pytest.raises(FileNotFoundError, match="selecao.py tudo"):
        pipeline.main(escolhas=tmp_path / "nao_existe.json", saida=tmp_path, figuras=tmp_path)


def test_escolhas_incompleta_orienta_rodar_selecao(tmp_path):
    caminho = tmp_path / "escolhas.json"
    caminho.write_text(json.dumps({"FOODS": ESCOLHA}))
    with pytest.raises(ValueError, match="selecao.py tudo"):
        pipeline.main(escolhas=caminho, saida=tmp_path, figuras=tmp_path)
