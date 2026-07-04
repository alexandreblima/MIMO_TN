#!/usr/bin/env python3
"""
run_deepmimo_experiments.py
CLI para executar experimentos (synthetic e DeepMIMO) a partir de YAMLs.

Uso:
  python run_deepmimo_experiments.py --help
  python run_deepmimo_experiments.py --list
  python run_deepmimo_experiments.py --config exp5_deepmimo_snr.yaml
  python run_deepmimo_experiments.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Garante que imports "core" e "experiments" funcionem
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Import do runner DeepMIMO (módulo)
try:
    from experiments.runner_deepmimo import run_deepmimo_experiment
except Exception as e:
    raise RuntimeError(
        "Falha ao importar experiments.runner_deepmimo.\n"
        "Verifique se existe experiments/runner_deepmimo.py e se ele está correto.\n"
        f"Erro original: {e}"
    )

DEFAULT_YAMLS = [
    "configs/exp1_pilots.yaml",
    "configs/exp4_tucker_vs_cp.yaml",
    "configs/exp14_deepmimo_hybrid_eval_strong_ft.yaml",
]


def _resolve_yaml(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    # tenta procurar no root
    p2 = ROOT / path_str
    if p2.is_file():
        return p2
    # tenta procurar em configs/
    p3 = ROOT / "configs" / path_str
    if p3.is_file():
        return p3
    # tenta procurar em experiments/configs (se existir)
    p4 = ROOT / "experiments" / "configs" / path_str
    if p4.is_file():
        return p4
    raise FileNotFoundError(f"YAML não encontrado: {path_str}")


def _default_yaml_paths() -> List[Path]:
    paths: List[Path] = []
    for name in DEFAULT_YAMLS:
        try:
            paths.append(_resolve_yaml(name))
        except FileNotFoundError:
            # não quebra: só ignora se algum não existir localmente
            pass
    return paths


def run_one(yaml_path: Path, verbose: bool) -> None:
    print("\n" + "=" * 72)
    print(f"RUN: {yaml_path}")
    print("=" * 72)
    _ = run_deepmimo_experiment(str(yaml_path), verbose=verbose)
    print(f"OK: {yaml_path.name}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_deepmimo_experiments.py",
        description="Executa experimentos do TN_MIMO via YAML (synthetic e DeepMIMO v4).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Caminho do YAML a executar (ex.: exp5_deepmimo_snr.yaml).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Executa todos os YAMLs padrão (exp1, exp4, exp14) que existirem localmente.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Lista os YAMLs padrão detectados e sai.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Imprime logs detalhados.",
    )

    args = parser.parse_args(argv)

    if args.list:
        found = _default_yaml_paths()
        print("YAMLs padrão detectados:")
        for p in found:
            print(f"  - {p}")
        if not found:
            print("  (nenhum encontrado; verifique onde estão seus YAMLs)")
        return 0

    if args.config is None and not args.all:
        # comportamento padrão: tentar rodar todos os padrões encontrados
        args.all = True

    if args.config is not None:
        run_one(_resolve_yaml(args.config), verbose=args.verbose)
        return 0

    # --all
    yamls = _default_yaml_paths()
    if not yamls:
        print("Nenhum YAML padrão encontrado. Use --config <arquivo.yaml>.")
        return 2

    for p in yamls:
        run_one(p, verbose=args.verbose)

    print("\n✓ Todos os experimentos concluídos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
