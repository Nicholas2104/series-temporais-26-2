"""Árvores (DecisionTree, RandomForest, GradientBoosting) na Tarefa 3.

Conjunto de colunas D, estratégias direta/recursiva e janelas 365/730/tudo, via
`features.prever_tabular`. Cada família entra com a grade e com o padrão da biblioteca.
"""
import itertools
from functools import partial

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from .backtest import Candidato, resumo, rodar, vencedor
from .config import RESULTADOS
from .dados import SERIES, carregar_covariaveis, carregar_split
from .features import CONJUNTOS, ESTRATEGIAS, JANELAS, prever_tabular

CLASSE = "arvore"
PROFUNDIDADES = {"dt": (4, 8, None), "rf": (4, 8, None), "gb": (2, 3, 5, 7, 9)}  # 7 e 9 entraram porque os vencedores ficaram na borda
N_ARVORES = (100, 300, 600)
FOLHAS = (1, 5, 20)
TAXA_GB = 0.05
_MODELOS = {"dt": DecisionTreeRegressor, "rf": RandomForestRegressor, "gb": GradientBoostingRegressor}
# hiperparâmetros que a grade fixa e que coincidem com o padrão da biblioteca
_PADRAO_COINCIDE = {
    "dt": {"max_depth": None, "min_samples_leaf": 1},
    "rf": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
}


def _criar_modelo(familia: str, **hiper):
    """Fábrica de módulo (picklável via partial); RF fica com n_jobs=1 (paralelismo é nos candidatos)."""
    if familia == "rf":
        hiper = {"n_jobs": 1, **hiper}
    return _MODELOS[familia](random_state=0, **hiper)


def prever_arvore(y_hist, cov, datas_prev, serie, familia, estrategia, janela, padrao=False, **hiper):
    fabrica = partial(_criar_modelo, familia, **hiper)
    return prever_tabular(fabrica, y_hist, cov, datas_prev, serie, CONJUNTOS["D"], estrategia, janela)


def prever_config(params: dict, y_hist, cov, datas_prev, serie) -> np.ndarray:
    """Reajusta uma configuração vencedora (params do backtest) e prevê datas_prev."""
    return prever_arvore(y_hist, cov, datas_prev, serie, **params)


def _grade(familia: str):
    d = PROFUNDIDADES[familia]
    if familia == "dt":
        for p, f in itertools.product(d, FOLHAS):
            yield {"max_depth": p, "min_samples_leaf": f}
    else:
        extra = {"learning_rate": TAXA_GB} if familia == "gb" else {}
        for n, p, f in itertools.product(N_ARVORES, d, FOLHAS):
            yield {"n_estimators": n, "max_depth": p, "min_samples_leaf": f, **extra}


def _nome(familia, estrategia, janela, hiper, padrao) -> str:
    partes = [familia, estrategia]
    if "n_estimators" in hiper:
        partes.append(f"n{hiper['n_estimators']}")
    if "max_depth" in hiper:
        partes.append(f"d{hiper['max_depth']}")
    if "min_samples_leaf" in hiper:
        partes.append(f"f{hiper['min_samples_leaf']}")
    partes.append("j" + ("tudo" if janela is None else str(janela)))
    nome = "_".join(partes)
    return nome + "_padrao" if padrao else nome


def candidatos() -> list[Candidato]:
    lista = []
    for familia in ("dt", "rf", "gb"):
        for estrategia, janela in itertools.product(ESTRATEGIAS, JANELAS):
            configs = [(h, h_eh_padrao(familia, h)) for h in _grade(familia)]
            if familia == "gb":
                configs.append(({}, True))  # padrão da biblioteca (lr 0.1) é candidato à parte
            for hiper, padrao in configs:
                params = {"familia": familia, "estrategia": estrategia, "janela": janela, **hiper}
                if padrao:
                    params["padrao"] = True
                lista.append(Candidato(CLASSE, _nome(familia, estrategia, janela, hiper, padrao),
                                       params, prever_arvore))
    return lista


def h_eh_padrao(familia: str, hiper: dict) -> bool:
    ref = _PADRAO_COINCIDE.get(familia)
    return ref is not None and all(hiper[k] == v for k, v in ref.items())


def estagio(n_jobs: int) -> None:
    treino, _ = carregar_split()
    cov = carregar_covariaveis()
    df = rodar(candidatos(), treino, cov, SERIES, RESULTADOS / "backtest_arvore.csv", n_jobs)
    res = resumo(df)
    for serie in SERIES:
        v = vencedor(res, serie, CLASSE)
        print(f"{serie}: {v['candidato']} MASE={v['media']:.4f} ± {v['ep']:.4f}")
