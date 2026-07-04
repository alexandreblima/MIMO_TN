#!/usr/bin/env python3
"""
run_experiments.py
Script principal para executar experimentos TN-MIMO.

Uso:
    python run_experiments.py                     # Roda todos os experimentos
    python run_experiments.py exp1_pilots         # Roda experimento específico
    python run_experiments.py --list              # Lista experimentos disponíveis
    python run_experiments.py --quick             # Modo rápido (menos MC runs)
"""

import argparse
import sys
from pathlib import Path
import yaml

# Adicionar diretórios ao path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend não-interativo
import matplotlib.pyplot as plt

from experiments import (
    ExperimentConfig, ExperimentRunner, 
    plot_nmse_vs_sweep, load_and_plot_results
)


def _is_deepmimo_yaml(path: Path) -> bool:
    try:
        with path.open("r") as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        return False
    if str(data.get("channel_source", "synthetic")).lower() == "deepmimo":
        return True
    return "deepmimo_scenario" in data


def list_experiments():
    """Lista experimentos disponíveis."""
    config_dir = ROOT / 'configs'
    print("\nExperimentos disponíveis:")
    print("-" * 40)
    for f in sorted(config_dir.glob('*.yaml')):
        if _is_deepmimo_yaml(f):
            continue
        config = ExperimentConfig.from_yaml(str(f))
        print(f"  {f.stem:20s} - {config.description}")
    print()


def run_experiment(name: str, quick: bool = False, verbose: bool = True):
    """
    Executa um experimento por nome.
    
    Args:
        name: Nome do experimento (sem .yaml)
        quick: Se True, reduz MC runs para teste rápido
        verbose: Se True, imprime progresso
    """
    config_path = ROOT / 'configs' / f'{name}.yaml'
    
    if not config_path.exists():
        print(f"Erro: Config não encontrada: {config_path}")
        return None
    
    config = ExperimentConfig.from_yaml(str(config_path))
    
    if quick:
        config.mc_runs = 3
        print(f"[MODO RÁPIDO] mc_runs reduzido para {config.mc_runs}")
    
    runner = ExperimentRunner(config, verbose=verbose)
    result = runner.run()
    
    # Gerar plot
    sweep_values = np.array(result.sweep_values)
    nmse_arrays = result.get_nmse_arrays()
    
    # Labels
    sweep_labels = {
        'pilot_ratio': r'$\rho$',
        'snr': 'SNR (dB)',
        'L_paths': 'Number of Paths L',
        'ranks': 'Tucker Rank'
    }
    sweep_label = sweep_labels.get(config.sweep_var, config.sweep_var)
    
    
    # Criar diretório de resultados
    results_dir = ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    
    save_path = str(results_dir / f'{name}_plot.png')
    
    plot_nmse_vs_sweep(
        sweep_values=sweep_values,
        nmse_dict=nmse_arrays,
        sweep_label=sweep_label,
        title=None,
        save_path=save_path,
        show=False
    )
    
    print(f"\nPlot salvo: {save_path}")
    
    return result


def run_all(quick: bool = False):
    """Executa todos os experimentos."""
    config_dir = ROOT / 'configs'
    results = {}
    
    for f in sorted(config_dir.glob('*.yaml')):
        if _is_deepmimo_yaml(f):
            continue
        name = f.stem
        print(f"\n{'='*60}")
        print(f"Executando: {name}")
        print('='*60)
        
        result = run_experiment(name, quick=quick)
        if result:
            results[name] = result
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Executa experimentos TN-MIMO',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
    python run_experiments.py                  # Roda todos
    python run_experiments.py exp1_pilots      # Roda um específico
    python run_experiments.py --quick          # Modo rápido
    python run_experiments.py --list           # Lista disponíveis
        """
    )
    
    parser.add_argument('experiment', nargs='?', default=None,
                        help='Nome do experimento (sem .yaml)')
    parser.add_argument('--list', '-l', action='store_true',
                        help='Lista experimentos disponíveis')
    parser.add_argument('--quick', '-q', action='store_true',
                        help='Modo rápido (menos MC runs)')
    parser.add_argument('--all', '-a', action='store_true',
                        help='Executa todos os experimentos')
    parser.add_argument('--verbose', '-v', action='store_true', default=True,
                        help='Modo verbose')
    
    args = parser.parse_args()
    
    if args.list:
        list_experiments()
        return
    
    if args.all or args.experiment is None:
        run_all(quick=args.quick)
    else:
        run_experiment(args.experiment, quick=args.quick, verbose=args.verbose)


if __name__ == '__main__':
    main()
