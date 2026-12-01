import json

import numpy as np
import pandas as pd
import pytest

from src import campeao
from src.backtest import COLUNAS, resumo
from src.config import ORIGENS

CLASSES = ("naive_sazonal", "sarima", "linear", "arvore", "rede")


def _linhas(classe, serie, candidato, medias, params=None):
    """8 origens com MASE = média +/- desvio pequeno (média exata, ep conhecido)."""
    desvios = np.array([-1, 1, -1, 1, -1, 1, -1, 1]) * 0.01
    return [{"classe": classe, "series": serie, "candidato": candidato,
             "params": json.dumps(params or {"k": candidato}), "origem": o.strftime("%Y-%m-%d"),
             "mase": medias + d, "erro": ""} for o, d in zip(ORIGENS, desvios)]


def _backtest(medias: dict, omitir=()):
    """medias[(serie, classe)] = lista de médias; um candidato por entrada."""
    linhas = []
    for (serie, classe), lista in medias.items():
        if (serie, classe) in omitir:
            continue
        for i, m in enumerate(lista):
            linhas += _linhas(classe, serie, f"{classe}_{i}", m)
    return pd.DataFrame(linhas, columns=COLUNAS)


MEDIAS = {
    ("A", "naive_sazonal"): [1.0], ("A", "sarima"): [0.9, 0.95], ("A", "linear"): [0.8, 0.85],
    ("A", "arvore"): [0.7, 0.9], ("A", "rede"): [0.75],
    ("B", "naive_sazonal"): [1.0], ("B", "sarima"): [0.6], ("B", "linear"): [0.9],
    ("B", "arvore"): [0.602], ("B", "rede"): [1.2],
}


def test_escolher_vencedores_por_classe_e_campeao():
    esc = campeao.escolher(resumo(_backtest(MEDIAS)))
    assert set(esc) == {"A", "B"}
    for s in esc:
        assert set(esc[s]) == {*CLASSES, "campeao"}
    assert esc["A"]["arvore"]["candidato"] == "arvore_0"
    assert esc["A"]["sarima"]["candidato"] == "sarima_0"
    assert esc["A"]["campeao"]["classe"] == "arvore"
    assert esc["A"]["campeao"]["segundo"] == "rede_0"  # vice entre os vencedores de classe
    assert esc["A"]["campeao"]["media_segundo"] == pytest.approx(0.75)
    assert esc["B"]["campeao"]["classe"] == "sarima"


def test_empate_compara_campeao_com_vice_entre_vencedores_de_classe():
    esc = campeao.escolher(resumo(_backtest(MEDIAS)))
    assert esc["A"]["campeao"]["empate"] is False       # 0.70 vs 0.75, ep ~0.0035
    assert esc["B"]["campeao"]["segundo"] == "arvore_0"
    assert esc["B"]["campeao"]["empate"] is True        # 0.600 vs 0.602 dentro de 1 ep


def test_resultado_e_json_serializavel():
    esc = campeao.escolher(resumo(_backtest(MEDIAS)))
    assert json.loads(json.dumps(esc)) == esc


def test_classe_sem_candidato_completo_falha_com_mensagem():
    bt = _backtest(MEDIAS, omitir=[("B", "rede")])
    with pytest.raises(ValueError, match="B.*rede"):
        campeao.escolher(resumo(bt))


def test_estagio_escreve_resumo_e_escolhas(tmp_path, monkeypatch):
    monkeypatch.setattr(campeao, "RESULTADOS", tmp_path)
    bt = _backtest(MEDIAS)
    for classe, nome in (("naive_sazonal", "sarima"), ("sarima", "sarima"), ("linear", "linear"),
                         ("arvore", "arvore"), ("rede", "rede")):
        parte = bt[bt["classe"] == classe]
        parte.to_csv(tmp_path / f"backtest_{nome}.csv", mode="a",
                     header=not (tmp_path / f"backtest_{nome}.csv").exists(), index=False)
    campeao.estagio(1)
    assert (tmp_path / "resumo_backtest.csv").exists()
    esc = json.loads((tmp_path / "escolhas.json").read_text())
    assert esc["A"]["campeao"]["classe"] == "arvore"


def test_estagio_arquivo_ausente_falha_nomeando_o_arquivo(tmp_path, monkeypatch):
    monkeypatch.setattr(campeao, "RESULTADOS", tmp_path)
    with pytest.raises(FileNotFoundError, match="backtest_sarima.csv"):
        campeao.estagio(1)
