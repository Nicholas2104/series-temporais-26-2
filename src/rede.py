"""Redes neurais (Tarefa 4): MLP tabular e redes sequenciais (LSTM/GRU).

Toda escolha é feita no backtest de 8 origens (`backtest.rodar`). Regras:
- `prever_rede` só enxerga y até a origem (último dia de y_hist);
- padronização de X e de y usa apenas estatísticas da janela de ajuste;
- sem early stopping nem split de validação: o número de épocas é hiperparâmetro
  {50, 100, 200}, obtido num único treino até 200 épocas com "fotos" das previsões
  em 50, 100 e 200 (dict {"ep50", "ep100", "ep200"});
- cada previsão é a média das sementes SEMENTES naquela foto, cortada em 0.
"""
import itertools

import numpy as np
import pandas as pd
import torch
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn

from .backtest import Candidato, resumo, rodar, vencedor
from .config import H, RESULTADOS, SEMENTES
from .dados import SERIES, carregar_covariaveis, carregar_split
from .features import (CONJUNTOS, JANELAS, _construir, matriz_futura_direta, preparar,
                       prever_recursivo)

CLASSE = "rede"
EPOCAS = (50, 100, 200)
LOOKBACK = 56  # dias de entrada da rede sequencial

# MLP (sklearn)
MLP_ESTRATEGIAS = ("direta", "recursiva")
MLP_HIDDEN = ((16,), (32, 16), (64, 32))  # (64, 32) e alpha 0,01 entraram: vencedores na borda
MLP_ALPHAS = (0.01, 0.1, 1.0, 10.0)
MLP_LR, MLP_BATCH = 1e-3, 32

# sequencial (torch), estratégia direta multi-saída
SEQ_CELULAS = ("lstm", "gru")
SEQ_HIDDEN = (16, 32)
SEQ_WD = (1e-4, 1e-3)
SEQ_LR, SEQ_BATCH = 1e-3, 64


def _rotulo(e: int) -> str:
    return f"ep{e}"


def _padronizar_y(y: np.ndarray) -> tuple[float, float]:
    m, s = float(np.mean(y)), float(np.std(y))
    return m, (s if np.isfinite(s) and s > 0 else 1.0)


def _media_sementes(por_semente: list[dict], epocas) -> dict:
    return {_rotulo(e): np.clip(np.mean([p[e] for p in por_semente], axis=0), 0, None) for e in epocas}


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

def _mlp_semente(ctx, Xz, yz, scaler, my, sy, datas_prev, hidden, alpha, semente, epocas) -> dict:
    modelo = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, solver="adam",
                          learning_rate_init=MLP_LR, batch_size=MLP_BATCH, random_state=semente)

    def prever_linha(X: pd.DataFrame) -> np.ndarray:
        return modelo.predict(scaler.transform(X.to_numpy(dtype=float))) * sy + my

    fotos = {}
    for ep in range(1, max(epocas) + 1):
        modelo.partial_fit(Xz, yz)  # uma passada (época) pelos dados por chamada
        if ep in epocas:
            if ctx.estrategia == "direta":
                fotos[ep] = prever_linha(matriz_futura_direta(ctx, datas_prev))
            else:  # o laço recursivo realimenta a previsão já desfeita a padronização
                fotos[ep] = prever_recursivo(prever_linha, ctx, datas_prev)
    return fotos


def _prever_mlp(y_hist, cov, datas_prev, serie, estrategia, hidden, alpha, janela, epocas, sementes) -> dict:
    ctx = preparar(y_hist, cov, serie, CONJUNTOS["D"], estrategia, janela)
    scaler = StandardScaler().fit(ctx.X.to_numpy(dtype=float))
    Xz = scaler.transform(ctx.X.to_numpy(dtype=float))
    my, sy = _padronizar_y(ctx.y.to_numpy(dtype=float))
    yz = (ctx.y.to_numpy(dtype=float) - my) / sy
    hidden = tuple(int(h) for h in hidden)
    fotos = [_mlp_semente(ctx, Xz, yz, scaler, my, sy, datas_prev, hidden, float(alpha), s, epocas)
             for s in sementes]
    return _media_sementes(fotos, epocas)


# ---------------------------------------------------------------------------
# Rede sequencial (LSTM/GRU), direta multi-saída
# ---------------------------------------------------------------------------

class RedeSeq(nn.Module):
    """Célula recorrente sobre [y_z, exógenas] dos LOOKBACK dias até a âncora; a cabeça
    junta o último estado oculto às exógenas dos H dias-alvo e solta H saídas."""

    def __init__(self, celula: str, n_exog: int, hidden: int, h: int = H):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[celula]
        self.rnn = rnn(input_size=1 + n_exog, hidden_size=hidden, batch_first=True)
        self.cabeca = nn.Linear(hidden + h * n_exog, h)

    def forward(self, seq: torch.Tensor, exog_alvo: torch.Tensor) -> torch.Tensor:
        saida, _ = self.rnn(seq)
        return self.cabeca(torch.cat([saida[:, -1, :], exog_alvo.flatten(1)], dim=1))


def _ancoras(n: int, janela) -> np.ndarray:
    """Posições s (em y_hist de tamanho n) com entrada s-LOOKBACK+1..s dentro de y_hist,
    alvos s+1..s+H até a origem (n-1) e, com janela, alvos nos últimos `janela` dias."""
    inicio = LOOKBACK - 1
    if janela:
        inicio = max(inicio, n - janela - 1)
    fim = n - 1 - H
    if fim < inicio:
        raise ValueError(f"histórico curto demais para a rede sequencial (n={n})")
    return np.arange(inicio, fim + 1)


def _tensores_seq(y_hist, cov, datas_prev, serie, janela):
    """Monta amostras de treino e a entrada de previsão, tudo na escala padronizada."""
    if len(datas_prev) != H:
        raise ValueError(f"a rede sequencial prevê exatamente {H} dias")
    y_hist = y_hist.astype(float)
    n = len(y_hist)
    # mesmas colunas/estatística de preço (só janela) que o conjunto A tabular
    ctx = preparar(y_hist, cov, serie, CONJUNTOS["A"], "direta", janela)
    idx = y_hist.index.append(pd.DatetimeIndex(datas_prev))
    exog = _construir(idx, y_hist, cov, serie, ctx.blocos, "direta", ctx.preco_media,
                      ctx.preco_desvio)[ctx.X.columns].to_numpy(dtype=np.float32, copy=True)

    y_fit = y_hist.iloc[-janela:] if janela else y_hist
    my, sy = _padronizar_y(y_fit.to_numpy())
    yz = ((y_hist.to_numpy() - my) / sy).astype(np.float32)
    passo = np.concatenate([yz[:, None], exog[:n]], axis=1)  # [y_z, exógenas] por dia

    anc = _ancoras(n, janela)
    janela_ent = anc[:, None] + np.arange(-LOOKBACK + 1, 1)[None, :]
    janela_alvo = anc[:, None] + np.arange(1, H + 1)[None, :]
    X_seq = torch.from_numpy(passo[janela_ent])
    X_exog = torch.from_numpy(exog[janela_alvo])
    alvo = torch.from_numpy(yz[janela_alvo])
    # previsão: âncora = origem (n-1), exógenas de datas_prev (posições n..n+H-1)
    P_seq = torch.from_numpy(passo[n - LOOKBACK:n][None])
    P_exog = torch.from_numpy(exog[n:n + H][None])
    return X_seq, X_exog, alvo, P_seq, P_exog, my, sy, exog.shape[1]


def _seq_semente(dados, celula, hidden, wd, semente, epocas) -> dict:
    X_seq, X_exog, alvo, P_seq, P_exog, my, sy, n_exog = dados
    torch.manual_seed(semente)
    rede = RedeSeq(celula, n_exog, hidden)
    otim = torch.optim.Adam(rede.parameters(), lr=SEQ_LR, weight_decay=wd)
    perda = nn.MSELoss()
    gerador = torch.Generator().manual_seed(semente)
    fotos = {}
    for ep in range(1, max(epocas) + 1):
        rede.train()
        for lote in torch.randperm(len(alvo), generator=gerador).split(SEQ_BATCH):
            otim.zero_grad()
            perda(rede(X_seq[lote], X_exog[lote]), alvo[lote]).backward()
            otim.step()
        if ep in epocas:
            rede.eval()
            with torch.no_grad():
                fotos[ep] = rede(P_seq, P_exog).numpy().ravel().astype(float) * sy + my
    return fotos


def _prever_seq(y_hist, cov, datas_prev, serie, celula, hidden, wd, janela, epocas, sementes) -> dict:
    dados = _tensores_seq(y_hist, cov, datas_prev, serie, janela)
    fotos = [_seq_semente(dados, celula, int(hidden), float(wd), s, epocas) for s in sementes]
    return _media_sementes(fotos, epocas)


# ---------------------------------------------------------------------------
# Contrato do backtest
# ---------------------------------------------------------------------------

def prever_rede(y_hist, cov, datas_prev, serie, modelo, epocas=None, sementes=None, **params) -> dict:
    """Função `prever` do backtest: devolve {"ep<e>": previsão} para cada e em `epocas`.
    `epocas`/`sementes` só são trocados em testes (padrão: EPOCAS e SEMENTES)."""
    torch.set_num_threads(1)  # o paralelismo vem dos processos do joblib
    epocas = tuple(sorted(epocas or EPOCAS))
    sementes = tuple(SEMENTES if sementes is None else sementes)
    if modelo == "mlp":
        return _prever_mlp(y_hist, cov, datas_prev, serie, epocas=epocas, sementes=sementes, **params)
    if modelo == "seq":
        return _prever_seq(y_hist, cov, datas_prev, serie, epocas=epocas, sementes=sementes, **params)
    raise ValueError(f"modelo desconhecido: {modelo}")


def prever_config(params: dict, y_hist, cov, datas_prev, serie, sementes=None) -> np.ndarray:
    """Ajusta a configuração escolhida (inclui `variante`, ex. "ep100") e devolve a previsão.
    Treina só até a época da variante: a foto em e de um treino maior é idêntica."""
    params = dict(params)
    variante = params.pop("variante")
    e = int(variante.removeprefix("ep"))
    return prever_rede(y_hist, cov, datas_prev, serie, epocas=(e,), sementes=sementes, **params)[variante]


def _nome_janela(janela) -> str:
    return "tudo" if janela is None else str(janela)


def candidatos() -> list[Candidato]:
    cands = []
    for estrategia, hidden, alpha, janela in itertools.product(MLP_ESTRATEGIAS, MLP_HIDDEN, MLP_ALPHAS, JANELAS):
        nome = f"mlp_{estrategia}_h{'-'.join(map(str, hidden))}_a{alpha:g}_j{_nome_janela(janela)}"
        params = {"modelo": "mlp", "estrategia": estrategia, "hidden": list(hidden),
                  "alpha": alpha, "janela": janela}
        cands.append(Candidato(CLASSE, nome, params, prever_rede))
    for celula, hidden, wd, janela in itertools.product(SEQ_CELULAS, SEQ_HIDDEN, SEQ_WD, JANELAS):
        nome = f"{celula}_h{hidden}_wd{wd:g}_j{_nome_janela(janela)}"
        params = {"modelo": "seq", "celula": celula, "hidden": hidden, "wd": wd, "janela": janela}
        cands.append(Candidato(CLASSE, nome, params, prever_rede))
    return cands


def estagio(n_jobs: int) -> None:
    treino, _ = carregar_split()
    cov = carregar_covariaveis()
    df = rodar(candidatos(), treino, cov, SERIES, RESULTADOS / "backtest_rede.csv", n_jobs)
    res = resumo(df)
    for serie in SERIES:
        v = vencedor(res, serie, CLASSE)
        print(f"{serie}: {v['candidato']}  MASE={v['media']:.3f} (ep {v['ep']:.3f})"
              f"  2º={v['segundo']}{'  [empate]' if v['empate'] else ''}")
