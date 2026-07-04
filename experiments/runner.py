#!/usr/bin/env python3
"""
experiments/runner.py
Framework para execução de experimentos.
"""

import numpy as np
import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, field, asdict
import sys

# Adicionar core ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import (
    ChannelConfig, generate_mmwave_channel, PilotMask, observe_channel,
    compute_noise_variance,
    create_estimator, nmse, nmse_observed, ExperimentStats,
    estimate_lmmse_covariance, estimate_lmmse_frequency_covariance
)


def _normalize_tensor_nn_variants(raw_variants: Any) -> Dict[str, Dict[str, Any]]:
    """Normalize optional Tensor-NN variant configs loaded from YAML."""
    if not isinstance(raw_variants, dict):
        return {}

    normalized: Dict[str, Dict[str, Any]] = {}
    for method_name, variant_cfg in raw_variants.items():
        if not isinstance(variant_cfg, dict):
            continue
        cfg = dict(variant_cfg)
        if "tucker_ranks" in cfg and isinstance(cfg["tucker_ranks"], list):
            cfg["tucker_ranks"] = tuple(cfg["tucker_ranks"])
        normalized[str(method_name)] = cfg
    return normalized


def _normalize_experiment_config_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize YAML payload before constructing the dataclass."""
    data = dict(data or {})

    if 'tucker_ranks' in data and isinstance(data['tucker_ranks'], list):
        data['tucker_ranks'] = tuple(data['tucker_ranks'])
    if 'tensor_nn_tucker_ranks' in data and isinstance(data['tensor_nn_tucker_ranks'], list):
        data['tensor_nn_tucker_ranks'] = tuple(data['tensor_nn_tucker_ranks'])

    if 'rank_candidates' in data and data['rank_candidates'] is not None:
        if not isinstance(data['rank_candidates'], list):
            data['rank_candidates'] = [data['rank_candidates']]
    if 'rank_selection_target' in data and data['rank_selection_target'] is not None:
        if isinstance(data['rank_selection_target'], str):
            data['rank_selection_target'] = [data['rank_selection_target']]

    if 'snr_reference' in data and data['snr_reference'] is not None:
        data['snr_reference'] = str(data['snr_reference']).lower()

    data['tensor_nn_variants'] = _normalize_tensor_nn_variants(data.get('tensor_nn_variants'))
    if data.get('method_styles') is None:
        data['method_styles'] = {}

    return data


@dataclass
class ExperimentConfig:
    """Configuração de um experimento."""
    name: str
    description: str = ""
    
    # Canal
    Nr: int = 32
    Nt: int = 32
    Nf: int = 128
    L_paths: int = 5
    # Clustered synthetic channel (optional)
    n_clusters: Optional[int] = None
    rays_per_cluster: int = 1
    ang_spread_deg: float = 0.0
    delay_spread: float = 0.0
    
    # Estimadores
    methods: List[str] = field(default_factory=lambda: ['ls', 'tucker'])
    tucker_ranks: tuple = (4, 4, 6)
    tucker_iters: int = 20
    cp_rank: int = 5
    cp_iters: int = 50
    cp_inner: int = 5
    cp_method: str = 'projection'  # 'projection' ou 'weighted'
    cp_restarts: int = 1
    # Riemannian + Vandermonde Tucker
    rv_stage1_iters: int = 300
    rv_stage2_iters: int = 200
    rv_lr_stage1: float = 1e-3
    rv_lr_stage2: float = 1e-4
    rv_lambda_reg: float = 1e-4
    rv_tol: float = 1e-6
    rv_line_search: bool = True
    
    # Variáveis do experimento
    sweep_var: str = 'pilot_ratio'  # 'pilot_ratio', 'snr', 'L_paths', 'ranks'
    sweep_values: List[float] = field(default_factory=lambda: [0.04, 0.08, 0.12])
    
    # Fixos
    pilot_ratio: float = 0.08
    snr_db: float = 10.0
    snr_reference: str = "global"  # 'global' (Eq.16) ou 'observed' (Omega)
    pilot_pattern: str = 'random'

    # Seleção automática de rank
    rank_selection: bool = False
    rank_candidates: List[int] = field(default_factory=list)
    rank_selection_frac: float = 0.2
    rank_selection_target: List[str] = field(default_factory=lambda: ['tucker'])
    rank_selection_metric: str = 'val_nmse'

    # Tensor-NN / Hybrid
    tensor_nn_model_path: str = ""
    tensor_nn_low_rank_method: str = "tucker"  # 'tucker' ou 'cp'
    tensor_nn_tucker_ranks: tuple = (4, 4, 4)
    tensor_nn_cp_rank: int = 5
    tensor_nn_cp_method: str = "projection"
    tensor_nn_include_mask: Optional[bool] = None
    tensor_nn_include_low_rank_input: Optional[bool] = None
    tensor_nn_residual_scale_mode: str = "none"  # 'none' ou 'pilot_ls'
    tensor_nn_residual_scale_min: float = 0.0
    tensor_nn_residual_scale_max: float = 2.0
    tensor_nn_base_channels: int = 16
    tensor_nn_variants: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    method_styles: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # OMP baseline
    omp_n_grid_rx: int = 32
    omp_n_grid_tx: int = 32
    omp_sparsity: int = 4
    omp_mode: str = "joint"  # 'joint' (SOMP) ou 'per_subcarrier'

    # ResNet baseline
    resnet_model_path: str = ""
    resnet_base_channels: int = 32
    resnet_num_blocks: int = 4
    resnet_include_mask: bool = False

    # LMMSE baseline (covariance estimation)
    lmmse_cov_samples: int = 50
    lmmse_shrinkage: float = 0.05
    lmmse_diag_load: float = 1e-6
    # LMMSE-Oracle baseline (idealized covariance estimation budget)
    lmmse_oracle_cov_samples: int = 2000
    lmmse_oracle_shrinkage: float = 0.0
    lmmse_oracle_diag_load: float = 1e-8
    # LMMSE-Kron baseline (spatial + frequency separable prior)
    lmmse_kron_cov_samples: int = 0  # 0 => reuse lmmse_cov_samples
    lmmse_kron_shrinkage_spatial: float = 0.05
    lmmse_kron_diag_load_spatial: float = 1e-6
    lmmse_kron_shrinkage_freq: float = 0.05
    lmmse_kron_diag_load_freq: float = 1e-6
    lmmse_kron_prior_weight: float = 0.1
    lmmse_kron_cg_max_iters: int = 20
    lmmse_kron_cg_tol: float = 1e-5
    lmmse_kron_eig_floor_rel: float = 1e-6
    
    # Monte Carlo
    mc_runs: int = 10
    base_seed: int = 42
    
    # Output
    save_results: bool = True
    output_dir: str = 'results'
    plot_results: bool = True
    
    @classmethod
    def from_yaml(cls, path: str) -> 'ExperimentConfig':
        with open(path, 'r') as f:
            data = yaml.safe_load(f) or {}
        data = _normalize_experiment_config_dict(data)
        return cls(**data)
    
    def to_yaml(self, path: str):
        data = asdict(self)
        # Converter tuple para lista para YAML
        data['tucker_ranks'] = list(data['tucker_ranks'])
        data['tensor_nn_tucker_ranks'] = list(data['tensor_nn_tucker_ranks'])
        if isinstance(data.get('tensor_nn_variants'), dict):
            variants = {}
            for method_name, variant_cfg in data['tensor_nn_variants'].items():
                cfg = dict(variant_cfg)
                if 'tucker_ranks' in cfg and isinstance(cfg['tucker_ranks'], tuple):
                    cfg['tucker_ranks'] = list(cfg['tucker_ranks'])
                variants[method_name] = cfg
            data['tensor_nn_variants'] = variants
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)


@dataclass
class ExperimentResult:
    """Resultado de um experimento."""
    config: ExperimentConfig
    sweep_values: List[float]
    results: Dict[str, Dict[str, ExperimentStats]]  # method -> metric -> stats
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            'config': asdict(self.config),
            'sweep_values': self.sweep_values,
            'results': {
                method: {
                    metric: stats.summary()
                    for metric, stats in metrics.items()
                }
                for method, metrics in self.results.items()
            },
            'timestamp': self.timestamp
        }
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def get_nmse_arrays(self) -> Dict[str, np.ndarray]:
        """Retorna arrays de NMSE médio para cada método."""
        return {
            method: np.array([
                self.results[method][f'sweep_{i}'].mean
                for i in range(len(self.sweep_values))
            ])
            for method in self.results.keys()
        }


class ExperimentRunner:
    """Executor de experimentos."""
    
    def __init__(self, config: ExperimentConfig, verbose: bool = True):
        self.config = config
        self.verbose = verbose
        self._lmmse_cov_cache: Dict[Tuple, np.ndarray] = {}
        self._lmmse_oracle_cov_cache: Dict[Tuple, np.ndarray] = {}
        self._lmmse_cov_pair_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
        
    def _log(self, msg: str):
        if self.verbose:
            print(msg)
    
    def _create_channel_config(self, **overrides) -> ChannelConfig:
        """Cria config de canal com possíveis overrides."""
        return ChannelConfig(
            Nr=overrides.get('Nr', self.config.Nr),
            Nt=overrides.get('Nt', self.config.Nt),
            Nf=overrides.get('Nf', self.config.Nf),
            L=overrides.get('L_paths', self.config.L_paths),
            n_clusters=overrides.get('n_clusters', self.config.n_clusters),
            rays_per_cluster=overrides.get('rays_per_cluster', self.config.rays_per_cluster),
            ang_spread_deg=overrides.get('ang_spread_deg', self.config.ang_spread_deg),
            delay_spread=overrides.get('delay_spread', self.config.delay_spread),
        )

    def _resolve_tensor_nn_config(
        self,
        method: str,
        *,
        rank_override: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, Any]:
        """Resolve Tensor-NN kwargs for the base method or named ablation variants."""
        if method == 'tensor_nn':
            variant_cfg: Dict[str, Any] = {}
        else:
            variant_cfg = dict(self.config.tensor_nn_variants.get(method, {}))
            if not variant_cfg:
                raise ValueError(f"Tensor-NN variant not configured: {method}")

        resolved = {
            'model_path': self.config.tensor_nn_model_path,
            'low_rank_method': self.config.tensor_nn_low_rank_method,
            'tucker_ranks': rank_override if rank_override is not None else self.config.tensor_nn_tucker_ranks,
            'cp_rank': self.config.tensor_nn_cp_rank,
            'cp_method': self.config.tensor_nn_cp_method,
            'include_mask': self.config.tensor_nn_include_mask,
            'include_low_rank_input': self.config.tensor_nn_include_low_rank_input,
            'residual_scale_mode': self.config.tensor_nn_residual_scale_mode,
            'residual_scale_min': self.config.tensor_nn_residual_scale_min,
            'residual_scale_max': self.config.tensor_nn_residual_scale_max,
            'base_channels': self.config.tensor_nn_base_channels,
        }

        for key in (
            'model_path',
            'low_rank_method',
            'tucker_ranks',
            'cp_rank',
            'cp_method',
            'include_mask',
            'include_low_rank_input',
            'residual_scale_mode',
            'residual_scale_min',
            'residual_scale_max',
            'base_channels',
        ):
            if key in variant_cfg and variant_cfg[key] is not None:
                resolved[key] = variant_cfg[key]

        if rank_override is not None:
            resolved['tucker_ranks'] = rank_override

        return resolved
    
    def _create_estimators(self, **overrides) -> Dict[str, Any]:
        """Cria estimadores baseado na config."""
        estimators = {}
        ranks = overrides.get('ranks', self.config.tucker_ranks)
        cp_rank = overrides.get('cp_rank', self.config.cp_rank)
        lmmse_cov = overrides.get('lmmse_cov', None)
        lmmse_oracle_cov = overrides.get('lmmse_oracle_cov', None)
        lmmse_cov_spatial = overrides.get('lmmse_cov_spatial', None)
        lmmse_cov_freq = overrides.get('lmmse_cov_freq', None)
        
        for method in self.config.methods:
            if method == 'ls':
                estimators[method] = create_estimator('ls')
            elif method == 'tucker':
                estimators[method] = create_estimator(
                    'tucker',
                    ranks=ranks,
                    n_iters=self.config.tucker_iters
                )
            elif method == 'cp':
                estimators[method] = create_estimator(
                    'cp',
                    rank=cp_rank,
                    n_iters=self.config.cp_iters,
                    n_inner=self.config.cp_inner,
                    cp_method=self.config.cp_method,
                    n_restarts=self.config.cp_restarts
                )
            elif method == 'riemannian_vandermonde':
                estimators[method] = create_estimator(
                    'riemannian_vandermonde',
                    ranks=ranks,
                    stage1_iters=self.config.rv_stage1_iters,
                    stage2_iters=self.config.rv_stage2_iters,
                    lr_stage1=self.config.rv_lr_stage1,
                    lr_stage2=self.config.rv_lr_stage2,
                    lambda_reg=self.config.rv_lambda_reg,
                    tol=self.config.rv_tol,
                    line_search=self.config.rv_line_search,
                    base_seed=self.config.base_seed,
                    rx_antenna_shape=getattr(self.config, 'ue_antenna_shape', None),
                    tx_antenna_shape=getattr(self.config, 'bs_antenna_shape', None),
                )
            elif method == 'oracle':
                estimators[method] = create_estimator('oracle', ranks=ranks)
            elif method == 'tensor_nn' or method in self.config.tensor_nn_variants:
                tensor_nn_cfg = self._resolve_tensor_nn_config(
                    method,
                    rank_override=overrides.get('ranks', None),
                )
                estimators[method] = create_estimator(
                    'tensor_nn',
                    model_path=tensor_nn_cfg['model_path'],
                    low_rank_method=tensor_nn_cfg['low_rank_method'],
                    tucker_ranks=tensor_nn_cfg['tucker_ranks'],
                    cp_rank=tensor_nn_cfg['cp_rank'],
                    cp_method=tensor_nn_cfg['cp_method'],
                    include_mask=tensor_nn_cfg['include_mask'],
                    include_low_rank_input=tensor_nn_cfg['include_low_rank_input'],
                    residual_scale_mode=tensor_nn_cfg['residual_scale_mode'],
                    residual_scale_min=tensor_nn_cfg['residual_scale_min'],
                    residual_scale_max=tensor_nn_cfg['residual_scale_max'],
                    base_channels=tensor_nn_cfg['base_channels'],
                )
            elif method == 'omp':
                estimators[method] = create_estimator(
                    'omp',
                    n_grid_rx=self.config.omp_n_grid_rx,
                    n_grid_tx=self.config.omp_n_grid_tx,
                    sparsity=self.config.omp_sparsity,
                    mode=self.config.omp_mode,
                )
            elif method == 'resnet':
                estimators[method] = create_estimator(
                    'resnet',
                    model_path=self.config.resnet_model_path,
                    base_channels=self.config.resnet_base_channels,
                    num_blocks=self.config.resnet_num_blocks,
                    include_mask=self.config.resnet_include_mask,
                )
            elif method == 'lmmse':
                estimators[method] = create_estimator(
                    'lmmse',
                    cov=lmmse_cov,
                    shrinkage=self.config.lmmse_shrinkage,
                    diag_load=self.config.lmmse_diag_load,
                )
            elif method == 'lmmse_oracle':
                estimators[method] = create_estimator(
                    'lmmse',
                    cov=lmmse_oracle_cov,
                    shrinkage=self.config.lmmse_oracle_shrinkage,
                    diag_load=self.config.lmmse_oracle_diag_load,
                )
            elif method == 'lmmse_kron':
                estimators[method] = create_estimator(
                    'lmmse_kron',
                    cov_spatial=lmmse_cov_spatial,
                    cov_freq=lmmse_cov_freq,
                    shrinkage_spatial=self.config.lmmse_kron_shrinkage_spatial,
                    diag_load_spatial=self.config.lmmse_kron_diag_load_spatial,
                    shrinkage_freq=self.config.lmmse_kron_shrinkage_freq,
                    diag_load_freq=self.config.lmmse_kron_diag_load_freq,
                    prior_weight=self.config.lmmse_kron_prior_weight,
                    cg_max_iters=self.config.lmmse_kron_cg_max_iters,
                    cg_tol=self.config.lmmse_kron_cg_tol,
                    eig_floor_rel=self.config.lmmse_kron_eig_floor_rel,
                )
        
        return estimators

    def _create_estimator_for_method(self, method: str, *, ranks=None, cp_rank=None):
        method = method.lower()
        if method == 'ls':
            return create_estimator('ls')
        if method == 'tucker':
            return create_estimator(
                'tucker',
                ranks=ranks or self.config.tucker_ranks,
                n_iters=self.config.tucker_iters
            )
        if method == 'cp':
            return create_estimator(
                'cp',
                rank=cp_rank if cp_rank is not None else self.config.cp_rank,
                n_iters=self.config.cp_iters,
                n_inner=self.config.cp_inner,
                cp_method=self.config.cp_method,
                n_restarts=self.config.cp_restarts
            )
        if method == 'riemannian_vandermonde':
            return create_estimator(
                'riemannian_vandermonde',
                ranks=ranks or self.config.tucker_ranks,
                stage1_iters=self.config.rv_stage1_iters,
                stage2_iters=self.config.rv_stage2_iters,
                lr_stage1=self.config.rv_lr_stage1,
                lr_stage2=self.config.rv_lr_stage2,
                lambda_reg=self.config.rv_lambda_reg,
                tol=self.config.rv_tol,
                line_search=self.config.rv_line_search,
                base_seed=self.config.base_seed,
                rx_antenna_shape=getattr(self.config, 'ue_antenna_shape', None),
                tx_antenna_shape=getattr(self.config, 'bs_antenna_shape', None),
            )
        if method == 'oracle':
            return create_estimator('oracle', ranks=ranks or self.config.tucker_ranks)
        raise ValueError(f"Método desconhecido: {method}")

    def _sample_channels_for_cov(self, channel_config: ChannelConfig, n_samples: int, seed: int) -> np.ndarray:
        """Gera amostras de canais para estimar covariância (sintético)."""
        channels = []
        for i in range(int(n_samples)):
            channels.append(generate_mmwave_channel(channel_config, seed=seed + i))
        return np.stack(channels, axis=0)

    def _estimate_lmmse_cov_with_cache(
        self,
        channel_config: ChannelConfig,
        *,
        seed: int,
        n_samples: int,
        cache: Dict[Tuple, np.ndarray],
        cache_tag: str,
    ) -> Optional[np.ndarray]:
        """Estima covariância espacial para LMMSE com cache parametrizado."""
        if n_samples <= 0:
            return None

        key = (
            cache_tag,
            channel_config.Nr, channel_config.Nt, channel_config.Nf, channel_config.L,
            channel_config.n_clusters, channel_config.rays_per_cluster,
            channel_config.ang_spread_deg, channel_config.delay_spread,
            n_samples,
            getattr(self.config, "channel_source", "synthetic"),
            getattr(self.config, "deepmimo_scenario", None),
            tuple(getattr(self.config, "bs_antenna_shape", ()) or ()),
            tuple(getattr(self.config, "ue_antenna_shape", ()) or ()),
            float(getattr(self.config, "deepmimo_bandwidth", 0.0) or 0.0),
            float(getattr(self.config, "deepmimo_user_subsampling", 0.0) or 0.0),
            int(getattr(self.config, "deepmimo_max_ue", 0) or 0),
        )

        if key in cache:
            return cache[key]

        samples = self._sample_channels_for_cov(channel_config, n_samples, seed)
        cov = estimate_lmmse_covariance(samples)
        cache[key] = cov
        return cov

    def _estimate_lmmse_cov(self, channel_config: ChannelConfig, seed: int) -> Optional[np.ndarray]:
        """Estima covariância espacial para LMMSE prático (com cache)."""
        n_samples = int(self.config.lmmse_cov_samples)
        return self._estimate_lmmse_cov_with_cache(
            channel_config,
            seed=seed,
            n_samples=n_samples,
            cache=self._lmmse_cov_cache,
            cache_tag="lmmse_practical",
        )

    def _estimate_lmmse_oracle_cov(self, channel_config: ChannelConfig, seed: int) -> Optional[np.ndarray]:
        """Estima covariância espacial para LMMSE-Oracle (com cache)."""
        n_samples = int(self.config.lmmse_oracle_cov_samples)
        return self._estimate_lmmse_cov_with_cache(
            channel_config,
            seed=seed,
            n_samples=n_samples,
            cache=self._lmmse_oracle_cov_cache,
            cache_tag="lmmse_oracle",
        )

    def _estimate_lmmse_cov_pair(
        self, channel_config: ChannelConfig, seed: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Estima covariâncias espacial e de frequência para LMMSE-Kron."""
        n_samples_cfg = int(self.config.lmmse_kron_cov_samples)
        n_samples = n_samples_cfg if n_samples_cfg > 0 else int(self.config.lmmse_cov_samples)
        if n_samples <= 0:
            return None

        key = (
            channel_config.Nr, channel_config.Nt, channel_config.Nf, channel_config.L,
            channel_config.n_clusters, channel_config.rays_per_cluster,
            channel_config.ang_spread_deg, channel_config.delay_spread,
            n_samples,
            getattr(self.config, "channel_source", "synthetic"),
            getattr(self.config, "deepmimo_scenario", None),
            tuple(getattr(self.config, "bs_antenna_shape", ()) or ()),
            tuple(getattr(self.config, "ue_antenna_shape", ()) or ()),
            float(getattr(self.config, "deepmimo_bandwidth", 0.0) or 0.0),
            float(getattr(self.config, "deepmimo_user_subsampling", 0.0) or 0.0),
            int(getattr(self.config, "deepmimo_max_ue", 0) or 0),
        )

        if key in self._lmmse_cov_pair_cache:
            return self._lmmse_cov_pair_cache[key]

        samples = self._sample_channels_for_cov(channel_config, n_samples, seed)
        cov_spatial = estimate_lmmse_covariance(samples)
        cov_freq = estimate_lmmse_frequency_covariance(samples)
        pair = (cov_spatial, cov_freq)
        self._lmmse_cov_pair_cache[key] = pair
        return pair

    def _split_mask(self, mask: np.ndarray, val_frac: float, seed: int):
        val_frac = float(val_frac)
        if val_frac <= 0.0:
            return mask.copy(), np.zeros_like(mask, dtype=bool)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return mask.copy(), np.zeros_like(mask, dtype=bool)
        n_val = int(round(val_frac * idx.size))
        n_val = max(1, min(n_val, idx.size - 1)) if idx.size > 1 else 0
        if n_val <= 0:
            return mask.copy(), np.zeros_like(mask, dtype=bool)
        rng = np.random.default_rng(seed)
        val_idx = rng.choice(idx, size=n_val, replace=False)
        val_mask = np.zeros_like(mask, dtype=bool)
        val_mask.flat[val_idx] = True
        train_mask = mask.copy()
        train_mask.flat[val_idx] = False
        return train_mask, val_mask

    def _observed_mse(self, H_est: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> float:
        diff = (H_est - Y) * mask
        return float(np.mean(np.abs(diff) ** 2))

    def _select_rank_for_method(
        self,
        method: str,
        Y: np.ndarray,
        train_mask: np.ndarray,
        val_mask: np.ndarray,
        seed: int,
        candidates: List[int],
        metric: str,
    ) -> int:
        best_rank = int(candidates[0])
        best_score = float("inf")
        for i, r in enumerate(candidates):
            r_int = int(r)
            ranks = None
            cp_rank = None
            if method == 'tucker' or method == 'oracle':
                ranks = (r_int, r_int, int(1.5 * r_int))
            elif method == 'cp':
                cp_rank = r_int

            estimator = self._create_estimator_for_method(method, ranks=ranks, cp_rank=cp_rank)
            est_result = estimator.estimate(Y, train_mask, seed=seed + 31 * i)

            if metric == 'val_mse':
                score = self._observed_mse(est_result.H_est, Y, val_mask)
            else:
                score = nmse_observed(est_result.H_est, Y, val_mask)

            if score < best_score:
                best_score = score
                best_rank = r_int
        return best_rank

    def _select_rank_overrides(
        self,
        Y: np.ndarray,
        mask: np.ndarray,
        base_overrides: Dict[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        if not self.config.rank_selection or not self.config.rank_candidates:
            return base_overrides

        targets = self.config.rank_selection_target
        if isinstance(targets, str):
            targets = [targets]
        targets = [t.lower() for t in targets]
        targets = [t for t in targets if t in self.config.methods]

        if not targets:
            return base_overrides

        train_mask, val_mask = self._split_mask(mask, self.config.rank_selection_frac, seed)
        if np.sum(val_mask) == 0:
            return base_overrides

        overrides = dict(base_overrides)
        metric = (self.config.rank_selection_metric or 'val_nmse').lower()
        candidates = [int(r) for r in self.config.rank_candidates]

        if 'tucker' in targets and 'ranks' not in overrides:
            best_r = self._select_rank_for_method(
                method='tucker',
                Y=Y,
                train_mask=train_mask,
                val_mask=val_mask,
                seed=seed + 101,
                candidates=candidates,
                metric=metric,
            )
            overrides['ranks'] = (best_r, best_r, int(1.5 * best_r))

        if 'cp' in targets and 'cp_rank' not in overrides:
            best_r = self._select_rank_for_method(
                method='cp',
                Y=Y,
                train_mask=train_mask,
                val_mask=val_mask,
                seed=seed + 211,
                candidates=candidates,
                metric=metric,
            )
            overrides['cp_rank'] = int(best_r)

        return overrides
    
    def run_single(
        self,
        channel_config: ChannelConfig,
        pilot_ratio: float,
        snr_db: float,
        overrides: Dict[str, Any],
        seed: int
    ) -> Dict[str, float]:
        """Executa uma única realização."""
        
        # Gerar canal
        H = generate_mmwave_channel(channel_config, seed=seed)
        
        # Máscara de pilotos
        pilot_mask = PilotMask(
            shape=H.shape,
            pilot_ratio=pilot_ratio,
            seed=seed + 1,
            pattern=self.config.pilot_pattern
        )
        
        # Observações com ruído
        Y = observe_channel(
            H,
            pilot_mask.mask,
            snr_db=snr_db,
            seed=seed + 2,
            snr_reference=self.config.snr_reference,
        )
        noise_var = compute_noise_variance(
            H=H,
            mask=pilot_mask.mask,
            snr_db=snr_db,
            snr_reference=self.config.snr_reference,
        )

        # Seleção de rank (opcional)
        sel_overrides = self._select_rank_overrides(
            Y=Y,
            mask=pilot_mask.mask,
            base_overrides=overrides,
            seed=seed,
        )

        # Criar estimadores com overrides possivelmente ajustados
        estimators = self._create_estimators(**sel_overrides)

        # Estimar com cada método
        results = {}
        for name, estimator in estimators.items():
            if name == 'oracle':
                est_result = estimator.estimate(
                    Y,
                    pilot_mask.mask,
                    H_true=H,
                    snr_db=snr_db,
                    noise_var=noise_var,
                )
            else:
                est_result = estimator.estimate(
                    Y,
                    pilot_mask.mask,
                    seed=seed,
                    snr_db=snr_db,
                    noise_var=noise_var,
                )
            
            results[name] = est_result.nmse(H)
        
        return results
    
    def run(self) -> ExperimentResult:
        """Executa o experimento completo."""
        
        self._log(f"\n{'='*60}")
        self._log(f"Experimento: {self.config.name}")
        self._log(f"Sweep: {self.config.sweep_var} = {self.config.sweep_values}")
        self._log(f"MC runs: {self.config.mc_runs}")
        self._log(f"{'='*60}\n")
        
        # Inicializar resultados
        results = {method: {} for method in self.config.methods}
        
        for sweep_idx, sweep_val in enumerate(self.config.sweep_values):
            
            # Determinar parâmetros baseado no sweep
            overrides = {}
            pilot_ratio = self.config.pilot_ratio
            snr_db = self.config.snr_db
            
            if self.config.sweep_var == 'pilot_ratio':
                pilot_ratio = sweep_val
            elif self.config.sweep_var == 'snr':
                snr_db = sweep_val
            elif self.config.sweep_var == 'L_paths':
                overrides['L_paths'] = int(sweep_val)
            elif self.config.sweep_var == 'ranks':
                overrides['ranks'] = (int(sweep_val), int(sweep_val), int(sweep_val * 1.5))
            
            # Criar config e estimadores
            channel_config = self._create_channel_config(**overrides)

            # LMMSE covariance (if requested)
            if 'lmmse' in self.config.methods:
                lmmse_cov = self._estimate_lmmse_cov(
                    channel_config=channel_config,
                    seed=self.config.base_seed + 777 * sweep_idx,
                )
                overrides = dict(overrides)
                overrides['lmmse_cov'] = lmmse_cov

            if 'lmmse_oracle' in self.config.methods:
                lmmse_oracle_cov = self._estimate_lmmse_oracle_cov(
                    channel_config=channel_config,
                    seed=self.config.base_seed + 877 * sweep_idx,
                )
                overrides = dict(overrides)
                overrides['lmmse_oracle_cov'] = lmmse_oracle_cov

            if 'lmmse_kron' in self.config.methods:
                cov_pair = self._estimate_lmmse_cov_pair(
                    channel_config=channel_config,
                    seed=self.config.base_seed + 977 * sweep_idx,
                )
                if cov_pair is not None:
                    cov_spatial, cov_freq = cov_pair
                    overrides = dict(overrides)
                    overrides['lmmse_cov_spatial'] = cov_spatial
                    overrides['lmmse_cov_freq'] = cov_freq
            
            # Stats para este ponto de sweep
            stats = {method: ExperimentStats() for method in self.config.methods}
            
            # Monte Carlo
            for mc in range(self.config.mc_runs):
                seed = self.config.base_seed + 1000 * mc + sweep_idx
                
                mc_results = self.run_single(
                    channel_config=channel_config,
                    pilot_ratio=pilot_ratio,
                    snr_db=snr_db,
                    overrides=overrides,
                    seed=seed
                )
                
                for method, nmse_val in mc_results.items():
                    stats[method].add(nmse_val)
            
            # Armazenar
            for method in self.config.methods:
                results[method][f'sweep_{sweep_idx}'] = stats[method]
            
            # Log
            log_parts = [f"{self.config.sweep_var}={sweep_val:.3g}"]
            for method in self.config.methods:
                log_parts.append(f"{method}: {stats[method].mean:.4e} ± {stats[method].std:.4e}")
            self._log(" | ".join(log_parts))
        
        # Criar resultado
        exp_result = ExperimentResult(
            config=self.config,
            sweep_values=list(self.config.sweep_values),
            results=results
        )
        
        # Salvar se configurado
        if self.config.save_results:
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.config.name}_{timestamp}.json"
            exp_result.save(str(output_dir / filename))
            self._log(f"\nResultados salvos em: {output_dir / filename}")

            if getattr(self.config, "plot_results", False):
                try:
                    from experiments.plotting import load_and_plot_results
                    load_and_plot_results(
                        str(output_dir / filename),
                        save_dir=str(output_dir),
                        show=False,
                    )
                    self._log(f"Plot salvo em: {output_dir / (self.config.name + '_nmse.png')}")
                except Exception as e:
                    self._log(f"[plot] Falha ao gerar plot: {e}")
        
        return exp_result


def run_from_config(config_path: str, verbose: bool = True) -> ExperimentResult:
    """Executa experimento a partir de arquivo YAML."""
    config = ExperimentConfig.from_yaml(config_path)
    runner = ExperimentRunner(config, verbose=verbose)
    return runner.run()
