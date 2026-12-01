"""Seleção de modelos no backtest (estágio 1 do pipeline).

Pipeline em dois estágios: `selecao.py` escolhe hiperparâmetros e campeões apenas com o
backtest multi-origem dentro do treino (a validação nunca é usada para escolher);
`main.py` ajusta os vencedores no treino completo e publica o desempenho na validação.

Uso: python selecao.py <estagio> [--n-jobs N]
"""
import argparse
import importlib
import sys

ESTAGIOS = {"sarima": "src.sarima", "linear": "src.linear", "arvore": "src.arvore",
            "rede": "src.rede", "campeao": "src.campeao"}


def executar(estagio: str, n_jobs: int) -> None:
    try:
        modulo = importlib.import_module(ESTAGIOS[estagio])
    except ModuleNotFoundError as e:
        if e.name != ESTAGIOS[estagio]:
            raise
        sys.exit(f"estágio '{estagio}': módulo {ESTAGIOS[estagio]} ainda não existe")
    if not hasattr(modulo, "estagio"):
        sys.exit(f"estágio '{estagio}': {ESTAGIOS[estagio]} não define estagio(n_jobs)")
    modulo.estagio(n_jobs)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("estagio", choices=[*ESTAGIOS, "tudo"])
    p.add_argument("--n-jobs", type=int, default=1)
    args = p.parse_args(argv)
    for e in (ESTAGIOS if args.estagio == "tudo" else [args.estagio]):
        executar(e, args.n_jobs)


if __name__ == "__main__":
    main()
