"""Tabelas e figuras do relatório (A2). Tudo é lido de `resultados/` e dos CSVs publicados.

Nada aqui escolhe modelo: as escolhas estão em `resultados/escolhas.json` (backtest, estágio 1)
e a validação vem de `metricas.csv` / `previsoes_validacao.csv` (estágio 2, só publica).
"""
import json
import re
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import resumo
from .config import H, ORIGENS, RESULTADOS
from .dados import SERIES

RAIZ = RESULTADOS.parent
BASELINES = ["media", "naive", "naive_sazonal", "drift"]
CLASSES = ["sarima", "linear", "arvore", "rede"]
ORDEM_MODELOS = BASELINES + CLASSES
ROTULOS = {"media": "média", "naive": "naive", "naive_sazonal": "naive sazonal", "drift": "drift",
           "sarima": "SARIMA", "linear": "linear", "arvore": "árvore", "rede": "rede"}
CORES = {"media": "#b7c9d6", "naive": "#7f9aaf", "naive_sazonal": "#3d6f99", "drift": "#8d8d8d",
         "sarima": "#d85a30", "linear": "#6a4c93", "arvore": "#4f772d", "rede": "#c9184a",
         "real": "#222222"}
CORES_SERIES = {"store_total": "#1f4e79", "FOODS": "#2a9d8f", "HOBBIES": "#e9a03b"}
METRICAS = ("mae", "rmse", "mase")


def estilo() -> None:
    """Estilo único das figuras do relatório."""
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
                         "axes.titlesize": 11, "legend.frameon": False, "font.size": 9.5})


def _ordem_series(s: pd.Series) -> pd.Series:
    return s.map({n: i for i, n in enumerate(SERIES)}).fillna(len(SERIES))


# ---------------------------------------------------------------- backtest

def ler_backtest(classe: str, pasta: Path = RESULTADOS) -> pd.DataFrame:
    """Linhas cruas (uma por candidato × série × origem) de `backtest_<classe>.csv`."""
    return pd.read_csv(Path(pasta) / f"backtest_{classe}.csv", keep_default_na=False, na_values=[""],
                       dtype={"erro": str, "params": str, "origem": str})


def carregar_backtest(classe: str, pasta: Path = RESULTADOS) -> pd.DataFrame:
    """Resumo por (série, candidato): MASE médio nas 8 origens, erro-padrão e se está completo."""
    return resumo(ler_backtest(classe, pasta))


def cobertura(res: pd.DataFrame) -> pd.DataFrame:
    """Candidatos completos / total por série (mostra se um backtest ainda está rodando)."""
    g = res.groupby("series")["completo"]
    out = pd.DataFrame({"candidatos": g.size(), "completos": g.sum().astype(int)})
    return out.loc[[s for s in SERIES if s in out.index]]


def top_por_serie(res: pd.DataFrame, k: int = 5, classe: str | None = None) -> pd.DataFrame:
    """Os k menores MASE médios por série, só entre candidatos com as 8 origens."""
    sel = res[res["completo"].astype(bool)]
    if classe is not None:
        sel = sel[sel["classe"] == classe]
    sel = sel.assign(_o=_ordem_series(sel["series"])).sort_values(["_o", "media"])
    sel = sel.groupby("series", sort=False).head(k).copy()
    sel["posto"] = sel.groupby("series", sort=False).cumcount() + 1
    return sel[["series", "posto", "classe", "candidato", "media", "ep"]].reset_index(drop=True)


_RE_CONJUNTO = re.compile(r"^ols_(?:direta|recursiva)_([ABCD])_j")
_RE_STEPWISE = re.compile(r"_\[(.*)\]$")


def _conjunto(nome: str):
    if m := _RE_CONJUNTO.match(nome):
        return m.group(1)
    if m := _RE_STEPWISE.search(nome):
        return "stepwise[" + m.group(1) + "]"
    return None


def _arquitetura(p: dict):
    if p.get("modelo") == "seq":
        return p.get("celula")
    if p.get("modelo") is not None:
        return p["modelo"]
    return p.get("familia")


def expandir_params(res: pd.DataFrame) -> pd.DataFrame:
    """Abre o JSON de `params` em colunas e deriva conjunto (A–D), arquitetura, épocas e padrão.

    Os valores ficam com o tipo do JSON (dtype object), para 2 não virar 2.0; `janela` vira
    texto ('365', '730', 'tudo')."""
    params = [json.loads(p) for p in res["params"]]
    ex = pd.DataFrame(params, index=res.index, dtype=object)
    ex = ex.drop(columns=[c for c in ex.columns if c in res.columns])
    out = pd.concat([res, ex], axis=1)
    if "janela" in out:
        out["janela"] = ["tudo" if j is None or (isinstance(j, float) and np.isnan(j)) else str(j)
                         for j in out["janela"]]
    out["conjunto"] = [_conjunto(n) for n in res["candidato"]]
    out["arquitetura"] = [_arquitetura(p) for p in params]
    out["epocas"] = [int(p["variante"][2:]) if str(p.get("variante", "")).startswith("ep") else None
                     for p in params]
    out["padrao"] = [bool(p.get("padrao", False)) for p in params]
    return out


def melhor_por_grupo(res: pd.DataFrame, grupo: list[str]) -> pd.DataFrame:
    """Melhor candidato (menor MASE médio) de cada série × grupo, entre os completos."""
    ex = expandir_params(res)
    ex = ex[ex["completo"].astype(bool)]
    chaves = ["series", *grupo]
    idx = ex.groupby(chaves, dropna=False, sort=False)["media"].idxmin()
    out = ex.loc[idx.dropna().astype(int)] if len(idx) else ex.iloc[:0]
    out = out.assign(_o=_ordem_series(out["series"])).sort_values(["_o", "media"]).drop(columns="_o")
    return out.reset_index(drop=True)


def grade_melhor(res: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """Tabela série × (colunas) com o menor MASE médio de cada célula."""
    m = melhor_por_grupo(res, colunas)
    piv = m.pivot_table(index="series", columns=colunas, values="media", aggfunc="min")
    return piv.loc[[s for s in SERIES if s in piv.index]]


def _chave_ordem(v: str):
    try:
        return (0, float(v))
    except ValueError:
        return (1, v)


def perfil_hiper(res: pd.DataFrame, familia: str, hiper: str) -> pd.DataFrame:
    """Melhor MASE médio por valor de um hiperparâmetro (série × valor), sem os candidatos-padrão.

    Entram só candidatos em que o hiperparâmetro foi fixado pela grade (o ponto da grade que
    coincide com o padrão da biblioteca entra; o GB-padrão, sem hiperparâmetros, não).
    `None` (profundidade sem limite) vira a coluna 'None'. Mostra se o ótimo ficou na borda."""
    ex = expandir_params(res)
    ex = ex[ex["completo"].astype(bool)]
    if "familia" in ex:
        ex = ex[ex["familia"] == familia]
    params = [json.loads(p) for p in ex["params"]]
    ex = ex[[hiper in p for p in params]]
    ex = ex.assign(valor=[str(json.loads(p)[hiper]) for p in ex["params"]])
    piv = ex.pivot_table(index="series", columns="valor", values="media", aggfunc="min")
    piv = piv[sorted(piv.columns, key=_chave_ordem)]
    piv.columns.name = hiper
    return piv.loc[[s for s in SERIES if s in piv.index]]


def padrao_vs_grade(res: pd.DataFrame) -> pd.DataFrame:
    """Por série e família: melhor candidato-padrão da biblioteca vs melhor da família inteira.

    Em DT e RF o padrão coincide com um ponto da grade (marcado `padrao`); no GB o padrão
    (lr 0,1) é um candidato à parte. 'melhor' inclui o padrão, então a diferença é ≤ 0."""
    ex = expandir_params(res)
    ex = ex[ex["completo"].astype(bool)]
    g = ex.groupby(["series", "familia"])
    piv = pd.DataFrame({"padrão": ex[ex["padrao"]].groupby(["series", "familia"])["media"].min(),
                        "melhor": g["media"].min()})
    piv["melhor − padrão"] = piv["melhor"] - piv["padrão"]
    return piv.reindex(SERIES, level=0)


# ---------------------------------------------------------------- SARIMA

def ler_resultado(nome: str, pasta: Path = RESULTADOS) -> pd.DataFrame:
    return pd.read_csv(Path(pasta) / nome)


def resumo_aic(aic: pd.DataFrame) -> pd.DataFrame:
    """Por série: ajustes na grade, válidos e inválidos por motivo (inclui erro numérico)."""
    linhas = []
    for serie, g in aic.groupby("series", sort=False):
        linha = {"series": serie, "ajustes": len(g), "validos": int(g["valido"].astype(bool).sum())}
        for motivo, n in g["motivo"].dropna().value_counts().items():
            linha[motivo] = int(n)
        linha["erro numérico"] = int(g["erro"].notna().sum()) if "erro" in g else 0
        linhas.append(linha)
    return pd.DataFrame(linhas).fillna(0)


def top_aic(aic: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """As k ordens válidas de menor AIC por série, com ΔAIC para a melhor."""
    ok = aic[aic["valido"].astype(bool) & aic["aic"].notna()].copy()
    ok["ordem"] = [f"({p},{d},{q})({P},{D},{Q})7" for p, d, q, P, D, Q
                   in ok[["p", "d", "q", "P", "D", "Q"]].itertuples(index=False)]
    ok = ok.assign(_o=_ordem_series(ok["series"])).sort_values(["_o", "aic"])
    ok = ok.groupby("series", sort=False).head(k)
    ok["ΔAIC"] = ok["aic"] - ok.groupby("series")["aic"].transform("min")
    ok["posto"] = ok.groupby("series", sort=False).cumcount() + 1
    return ok[["series", "posto", "ordem", "aic", "ΔAIC"]].reset_index(drop=True)


def ordem_publicada(ordens: dict, serie: str) -> str:
    o, s = ordens[serie]["ordem"], ordens[serie]["sazonal"]
    return f"({o[0]},{o[1]},{o[2]})({s[0]},{s[1]},{s[2]}){s[3]}"


def tabela_ordens(ordens: dict) -> pd.DataFrame:
    """Ordem publicada, ordem de menor AIC e quantas tentativas a regra de backtest precisou."""
    linhas = []
    for serie in SERIES:
        o = ordens[serie]
        m = o["ordem_menor_aic"]
        linhas.append({"series": serie, "ordem publicada": ordem_publicada(ordens, serie),
                       "AIC": o["aic"], "ordem de menor AIC": f"({m[0]},{m[1]},{m[2]})({m[3]},{m[4]},{m[5]})7",
                       "tentativas": len(o["tentativas"]),
                       "falhas": "; ".join(f"{t['ordem']}{t['sazonal']} em {t['falhou_em']}"
                                           for t in o["tentativas"] if t["falhou_em"]) or "—"})
    return pd.DataFrame(linhas).set_index("series")


_RE_PARAM = re.compile(r"^(ar|ma)\.(S\.)?L(\d+)$")


def raizes_sarima(coef: pd.DataFrame, m: int = 7) -> pd.DataFrame:
    """Menor módulo das raízes de cada polinômio (AR, MA, AR sazonal, MA sazonal) por série.

    Convenção do statsmodels: AR = 1 − φ₁z − …, MA = 1 + θ₁z + …; nos sazonais a variável é
    z = B^m. Módulo > 1: estacionário/invertível; ≈ 1: raiz unitária (ex.: MA sazonal ≈ −1,
    sinal de diferenciação sazonal a mais)."""
    linhas = []
    for serie, g in coef.groupby("series", sort=False):
        polis = {}
        for nome, valor in zip(g["param"], g["valor"]):
            if not (mt := _RE_PARAM.match(nome)):
                continue
            tipo, sazonal, lag = mt.group(1), bool(mt.group(2)), int(mt.group(3))
            grau = lag // m if sazonal else lag
            rotulo = ("AR" if tipo == "ar" else "MA") + (" sazonal" if sazonal else "")
            polis.setdefault(rotulo, {})[grau] = -valor if tipo == "ar" else valor
        for rotulo, termos in polis.items():
            c = np.zeros(max(termos) + 1)
            c[0] = 1.0
            for grau, v in termos.items():
                c[grau] = v
            raizes = np.polynomial.polynomial.polyroots(c)
            linhas.append({"series": serie, "polinomio": rotulo, "grau": len(c) - 1,
                           "menor_modulo": float(np.min(np.abs(raizes)))})
    return pd.DataFrame(linhas, columns=["series", "polinomio", "grau", "menor_modulo"])


# ---------------------------------------------------------------- escolhas e validação

def carregar_escolhas(caminho: Path = RESULTADOS / "escolhas.json") -> dict:
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"{caminho} não existe: rode `python selecao.py campeao`")
    return json.loads(caminho.read_text())


def tabela_escolhas(escolhas: dict) -> pd.DataFrame:
    """Vencedor de cada classe e campeão por série: MASE médio ± ep, vice e flag de empate."""
    linhas = []
    for serie in SERIES:
        for classe, v in escolhas[serie].items():
            linhas.append({"series": serie, "classe": classe, "candidato": v["candidato"],
                           "estrategia": v.get("params", {}).get("estrategia"), "media": v["media"], "ep": v["ep"], "segundo": v.get("segundo"),
                           "media_segundo": v.get("media_segundo"), "empate": v.get("empate")})
    return pd.DataFrame(linhas).set_index(["series", "classe"])


def checar_frescor(escolhas: Path = RESULTADOS / "escolhas.json",
                   publicados=(RAIZ / "metricas.csv", RAIZ / "previsoes_validacao.csv")) -> None:
    """Os CSVs publicados precisam ser posteriores ao escolhas.json (evita ler a versão antiga)."""
    escolhas = Path(escolhas)
    if not escolhas.is_file():
        raise FileNotFoundError(f"{escolhas} não existe: rode `python selecao.py campeao` e `python main.py`")
    for arq in map(Path, publicados):
        if not arq.is_file() or arq.stat().st_mtime < escolhas.stat().st_mtime:
            raise AssertionError(f"{arq.name} é anterior a {escolhas.name}: rode `python main.py`")


def carregar_metricas(caminho: Path = RAIZ / "metricas.csv") -> pd.DataFrame:
    m = pd.read_csv(caminho)
    m["_s"], m["_m"] = _ordem_series(m["series"]), m["modelo"].map(ORDEM_MODELOS.index)
    return m.sort_values(["_s", "_m"]).drop(columns=["_s", "_m"]).reset_index(drop=True)


def tabela_validacao(metricas: pd.DataFrame, modelos=("naive_sazonal", *CLASSES)) -> pd.DataFrame:
    """MAE, RMSE e MASE na validação (28 dias), por série × modelo."""
    t = metricas[metricas["modelo"].isin(modelos)].set_index(["series", "modelo"])[list(METRICAS)]
    return t.rename(index=ROTULOS, level=1)


def perdas_para(metricas: pd.DataFrame, referencia: str, modelos=None,
                metricas_cols=METRICAS) -> pd.DataFrame:
    """Linhas (série, modelo, métrica) em que o modelo tem erro MAIOR que a referência."""
    modelos = [c for c in (modelos or CLASSES) if c != referencia]
    linhas = []
    for serie, g in metricas.groupby("series", sort=False):
        g = g.set_index("modelo")
        if referencia not in g.index:
            continue
        for modelo in modelos:
            if modelo not in g.index:
                continue
            for met in metricas_cols:
                v, r = float(g.loc[modelo, met]), float(g.loc[referencia, met])
                if v > r:
                    linhas.append({"series": serie, "modelo": modelo, "metrica": met,
                                   "valor": v, "referencia": r, "razao": v / r})
    return pd.DataFrame(linhas, columns=["series", "modelo", "metrica", "valor", "referencia", "razao"])


def perdas_para_naive(metricas: pd.DataFrame, modelos=None) -> pd.DataFrame:
    return perdas_para(metricas, "naive_sazonal", modelos)


# ---------------------------------------------------------------- conferência de números citados

def _numero(texto: str):
    """'-19,24' / '−19,24' / '28.128,8' / '0.05' -> (valor, casas decimais); None se não é número."""
    t = texto.strip().replace("−", "-")
    if "," in t:
        t = t.replace(".", "").replace(",", ".")
    try:
        valor = float(t)
    except ValueError:
        return None
    casas = len(t.split(".")[1]) if "." in t else 0
    return valor, casas


def conferir_numeros(numeros: dict[str, tuple[str, Callable]]) -> None:
    """Cada entrada: rótulo -> (como está no texto, função que lê o valor do arquivo).

    Números conferem se o valor do arquivo arredonda para o citado (meia unidade da última
    casa); textos (ex.: ordem do SARIMA) conferem por igualdade. Junta todas as divergências
    num único AssertionError."""
    erros = []
    for rotulo, (citado, obter) in numeros.items():
        real = obter()
        num = _numero(str(citado))
        if num is None or isinstance(real, str):
            ok = str(citado) == str(real)
        else:
            valor, casas = num
            ok = abs(float(real) - valor) <= 0.5 * 10 ** (-casas) + 1e-12
        if not ok:
            erros.append(f"{rotulo}: texto diz {citado!r}, arquivo dá {real!r}")
    if erros:
        raise AssertionError("números citados divergem dos arquivos:\n" + "\n".join(erros))


# ---------------------------------------------------------------- covariáveis

def tabela_covariaveis(cov: pd.DataFrame) -> pd.DataFrame:
    """Coluna de `covariaveis.csv` -> bloco de features em que entra (ou por que não entra)."""
    uso = {"snap_CA": ("snap", "indicador 0/1 do dia"),
           "event_type_1": ("evento", "1 se há evento no dia (tipo 1 ou 2 preenchido)"),
           "event_type_2": ("evento", "idem"),
           "event_name_1": ("—", "não entra: o nome repete a informação do tipo"),
           "event_name_2": ("—", "não entra: idem")}
    linhas = []
    for c in cov.columns:
        if c.startswith("preco_"):
            serie = c.removeprefix("preco_")
            linhas.append({"coluna": c, "bloco": "preco",
                           "como entra": f"z-score com média/desvio da janela de ajuste; só na série {serie}"})
        else:
            b, como = uso.get(c, ("—", "não usada"))
            linhas.append({"coluna": c, "bloco": b, "como entra": como})
    return pd.DataFrame(linhas).set_index("coluna")


# ---------------------------------------------------------------- figuras

def figura_origens(y: pd.Series, origens=ORIGENS, h: int = H, dias_antes: int = 90):
    """Janelas do backtest sobre o fim do treino: cada origem prevê os h dias seguintes."""
    estilo()
    dia = pd.Timedelta(days=1)
    ini = origens[0] - dias_antes * dia
    fig, (ax, ax_g) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, height_ratios=[2, 1.3],
                                   constrained_layout=True)
    trecho = y.loc[ini:]
    ax.plot(trecho.index, trecho.values, color=CORES_SERIES.get(y.name, "#1f4e79"), lw=0.9)
    ax.axvspan(origens[0] + dia, origens[-1] + h * dia, color="#999999", alpha=0.12,
               label="dias previstos em alguma origem")
    ax.set_ylabel("vendas")
    ax.set_title(f"{y.name}: trecho final do treino")
    ax.legend(loc="upper left")
    for i, o in enumerate(origens):
        ax_g.barh(i, (o - ini).days, left=ini, color="#c8d6e5", height=0.6)
        ax_g.barh(i, h, left=o + dia, color="#d85a30", height=0.6)
    ax_g.set_yticks(range(len(origens)), [o.strftime("%d/%m/%y") for o in origens])
    ax_g.invert_yaxis()
    ax_g.set_ylabel("origem")
    ax_g.set_title(f"{len(origens)} origens: histórico até a origem (azul) e {h} dias previstos (laranja)")
    ax_g.set_xlim(ini, origens[-1] + (h + 3) * dia)
    return fig


def figura_previsoes(val: pd.DataFrame, previsoes: pd.DataFrame,
                     modelos=("naive_sazonal", *CLASSES), treino: pd.DataFrame | None = None,
                     dias_treino: int = 28):
    """Previsões da validação vs realizado, uma linha por série."""
    estilo()
    fig, eixos = plt.subplots(len(SERIES), 1, figsize=(11, 3.1 * len(SERIES)), constrained_layout=True)
    for ax, serie in zip(np.atleast_1d(eixos), SERIES):
        if treino is not None:
            t = treino[serie].iloc[-dias_treino:]
            ax.plot(t.index, t.values, color="#999999", lw=1, label="treino (fim)")
        ax.plot(val.index, val[serie].values, color=CORES["real"], lw=2, label="realizado")
        p = previsoes[previsoes["series"] == serie]
        for modelo in modelos:
            q = p[p["modelo"] == modelo]
            ax.plot(pd.to_datetime(q["date"]), q["yhat"], color=CORES[modelo], lw=1.2,
                    ls="--" if modelo == "naive_sazonal" else "-", label=ROTULOS[modelo])
        ax.set_title(serie)
        ax.set_ylabel("vendas")
    np.atleast_1d(eixos)[0].legend(ncol=4, loc="upper left", fontsize=8)
    return fig


def figura_perfil(perfil: pd.DataFrame, titulo: str, rotulo_x: str):
    """MASE médio (melhor da grade) por valor de um hiperparâmetro, uma linha por série."""
    estilo()
    fig, ax = plt.subplots(figsize=(6.5, 3.4), constrained_layout=True)
    x = range(perfil.shape[1])
    for serie, linha in perfil.iterrows():
        ax.plot(x, linha.values, "o-", color=CORES_SERIES.get(serie), label=serie)
        i = int(np.nanargmin(linha.values))
        ax.plot(i, linha.values[i], "o", ms=11, mfc="none", color=CORES_SERIES.get(serie))
    ax.set_xticks(list(x), [str(c) for c in perfil.columns])
    ax.set_xlabel(rotulo_x)
    ax.set_ylabel("MASE médio (8 origens)")
    ax.set_title(titulo)
    ax.legend()
    return fig


def figura_vencedores(tab: pd.DataFrame):
    """MASE médio ± erro-padrão do vencedor de cada classe (e da barra) por série."""
    estilo()
    classes = ["naive_sazonal", *CLASSES]
    fig, eixos = plt.subplots(1, len(SERIES), figsize=(12, 3.4), sharey=False, constrained_layout=True)
    for ax, serie in zip(eixos, SERIES):
        t = tab.loc[serie].reindex(classes)
        ax.bar(range(len(classes)), t["media"], yerr=t["ep"], capsize=3,
               color=[CORES[c] for c in classes])
        ax.set_xticks(range(len(classes)), [ROTULOS[c] for c in classes], rotation=30)
        ax.set_title(serie)
    eixos[0].set_ylabel("MASE médio ± ep (8 origens)")
    return fig
