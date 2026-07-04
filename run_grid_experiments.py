#!/usr/bin/env python3
"""
run_grid_experiments.py
Executa um sweep 2D (grid) a partir de um YAML base.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List

import json
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.runner import ExperimentConfig, ExperimentRunner
from experiments.plotting import save_figure_multi

try:
    from experiments.runner_deepmimo import DeepMIMOExperimentConfig, DeepMIMOExperimentRunner
    HAS_DEEPMIMO_RUNNER = True
except Exception:
    HAS_DEEPMIMO_RUNNER = False


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def _apply_grid_override(cfg: Dict[str, Any], grid_var: str, value: Any) -> None:
    if grid_var == 'ranks':
        r = int(value)
        cfg['tucker_ranks'] = [r, r, int(1.5 * r)]
    elif grid_var == 'cp_rank':
        cfg['cp_rank'] = int(value)
    elif grid_var == 'pilot_ratio':
        cfg['pilot_ratio'] = float(value)
    elif grid_var == 'snr':
        cfg['snr_db'] = float(value)
    elif grid_var == 'L_paths':
        L = int(value)
        cfg['L_paths'] = L
        if cfg.get('tucker_ranks_by_L'):
            offset = int(cfg.get('tucker_rank_f_offset', 1))
            r3 = L + offset
            # opcionalmente limitar pela dimensão de frequência
            if 'Nf' in cfg:
                r3 = min(int(cfg['Nf']), r3)
            cfg['tucker_ranks'] = [L, L, r3]
    else:
        raise ValueError(f"grid_var desconhecida: {grid_var}")


def _label_for(var: str) -> str:
    labels = {
        'pilot_ratio': 'Pilot Ratio |Omega| / (Nr*Nt*Nf)',
        'snr': 'SNR (dB)',
        'L_paths': 'Number of Paths L',
        'ranks': 'Tucker Rank',
        'cp_rank': 'CP Rank',
    }
    return labels.get(var, var)


def _aggregate_grid(results_list: List[Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    if not results_list:
        return {}
    sweep_values = results_list[0].get('sweep_values', [])
    out: Dict[str, Any] = {}
    for method in methods:
        mat = []
        for res in results_list:
            metrics = res.get('results', {}).get(method, {})
            row = [metrics[f'sweep_{i}']['mean'] for i in range(len(sweep_values))]
            mat.append(row)
        out[method] = mat
    return out


def _plot_grid(grid_values: List[Any], sweep_values: List[Any], grid_results: Dict[str, Any],
               grid_var: str, sweep_var: str, save_dir: Path, name: str, log_scale: bool) -> None:
    grid_label = _label_for(grid_var)
    sweep_label = _label_for(sweep_var)

    for method, mat in grid_results.items():
        data = np.array(mat, dtype=float)
        fig, ax = plt.subplots(constrained_layout=True)
        norm = LogNorm() if log_scale else None
        im = ax.imshow(data, aspect='auto', origin='lower', norm=norm)
        ax.set_xlabel(sweep_label)
        ax.set_ylabel(grid_label)
        ax.set_xticks(range(len(sweep_values)))
        ax.set_xticklabels(sweep_values)
        ax.set_yticks(range(len(grid_values)))
        ax.set_yticklabels(grid_values)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('NMSE')
        # sem título (preferência para plots limpos)

        save_path = save_dir / f"{name}_grid_{method}"
        save_figure_multi(fig, str(save_path), formats=("png", "pdf", "svg"))
        plt.close(fig)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='run_grid_experiments.py',
        description='Executa grid sweep (2D) a partir de um YAML base.'
    )
    parser.add_argument('--config', type=str, required=True, help='YAML base com grid_var e grid_values')
    parser.add_argument('--quick', action='store_true', help='Reduz mc_runs para modo rápido')
    parser.add_argument('--verbose', action='store_true', help='Logs detalhados')

    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = ROOT / args.config
    if not cfg_path.is_file():
        cfg_path = ROOT / 'configs' / args.config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"YAML não encontrado: {args.config}")

    data = _load_yaml(cfg_path)

    grid_var = data.pop('grid_var', None)
    grid_values = data.pop('grid_values', None)
    grid_name_fmt = data.pop('grid_name_fmt', "{name}_{grid_var}{value}")
    grid_save_aggregate = bool(data.pop('grid_save_aggregate', True))
    grid_plot = bool(data.pop('grid_plot', False))
    grid_plot_log = bool(data.pop('grid_plot_log', True))
    # custom keys (not part of ExperimentConfig)
    tucker_ranks_by_L = bool(data.pop('tucker_ranks_by_L', False))
    tucker_rank_f_offset = int(data.pop('tucker_rank_f_offset', 1))
    data.pop('success_threshold', None)

    if grid_var is None or grid_values is None:
        raise ValueError("grid_var e grid_values são obrigatórios no YAML")

    if not isinstance(grid_values, list):
        grid_values = [grid_values]

    channel_source = str(data.get('channel_source', 'synthetic')).lower()
    if channel_source == 'deepmimo':
        if not HAS_DEEPMIMO_RUNNER:
            raise RuntimeError('DeepMIMO runner não está disponível neste ambiente.')
        cfg_cls = DeepMIMOExperimentConfig
        runner_cls = DeepMIMOExperimentRunner
    else:
        cfg_cls = ExperimentConfig
        runner_cls = ExperimentRunner

    base_name = data.get('name', 'grid_experiment')
    results_list: List[Dict[str, Any]] = []

    for value in grid_values:
        cfg_data = copy.deepcopy(data)
        cfg_data['name'] = grid_name_fmt.format(name=base_name, grid_var=grid_var, value=value)
        if tucker_ranks_by_L:
            cfg_data['tucker_ranks_by_L'] = True
            cfg_data['tucker_rank_f_offset'] = tucker_rank_f_offset
        _apply_grid_override(cfg_data, grid_var, value)
        cfg_data.pop('tucker_ranks_by_L', None)
        cfg_data.pop('tucker_rank_f_offset', None)

        cfg = cfg_cls(**cfg_data)
        if args.quick:
            cfg.mc_runs = min(int(cfg.mc_runs), 3)
            if hasattr(cfg, "tucker_iters"):
                cfg.tucker_iters = min(int(cfg.tucker_iters), 10)
            if hasattr(cfg, "cp_iters"):
                cfg.cp_iters = min(int(cfg.cp_iters), 20)

        runner = runner_cls(cfg, verbose=bool(args.verbose))
        result = runner.run()
        results_list.append(result.to_dict())

    if results_list and grid_save_aggregate:
        output_dir = Path(data.get('output_dir', 'results'))
        output_dir.mkdir(parents=True, exist_ok=True)
        sweep_var = results_list[0].get('config', {}).get('sweep_var', 'x')
        sweep_values = results_list[0].get('sweep_values', [])
        methods = results_list[0].get('config', {}).get('methods', [])

        grid_results = _aggregate_grid(results_list, methods)
        agg = {
            'name': base_name,
            'grid_var': grid_var,
            'grid_values': grid_values,
            'sweep_var': sweep_var,
            'sweep_values': sweep_values,
            'methods': methods,
            'results': grid_results,
            'runs': results_list,
        }

        out_path = output_dir / f"{base_name}_grid.json"
        with open(out_path, 'w') as f:
            json.dump(agg, f, indent=2)
        print(f"Grid salvo em: {out_path}")

        if grid_plot:
            _plot_grid(
                grid_values=grid_values,
                sweep_values=sweep_values,
                grid_results=grid_results,
                grid_var=grid_var,
                sweep_var=sweep_var,
                save_dir=output_dir,
                name=base_name,
                log_scale=grid_plot_log,
            )

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
