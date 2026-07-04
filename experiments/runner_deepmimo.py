#!/usr/bin/env python3
"""
experiments/runner_deepmimo.py
Framework para execução de experimentos com canais DeepMIMO.

Extends the base runner to support realistic ray-tracing channels.

Notas importantes (DeepMIMO v4):
- dm.load() carrega o dataset inteiro do cenário.
- A redução do dataset deve ser feita via dataset.trim(...).
- Este runner assume que o wrapper em core/deepmimo_channel.py implementa:
  - DeepMIMOConfig(
        scenario: str,
        active_bs: List[int],
        ue_idxs: Optional[List[int]],
        subcarrier_idxs: Optional[List[int]],
        Nr: int, Nt: int, Nf: int,
        bs_antenna_shape: Tuple[int,int,int],
        ue_antenna_shape: Tuple[int,int,int],
        bandwidth: float
    )
  - DeepMIMOChannelGenerator(config, download_if_missing=True).get_channel(seed=...) -> np.ndarray (Nr,Nt,Nf)
  - HAS_DEEPMIMO (bool)
"""

from __future__ import annotations

import sys
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

# Add project root to path (so `core` can be imported when running as a script)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (
    ChannelConfig,
    generate_mmwave_channel,
    PilotMask,
    observe_channel,
    compute_noise_variance,
    create_estimator,
    ExperimentStats,
)

# Base runner dataclasses
from experiments.runner import (
    ExperimentConfig,
    ExperimentResult,
    ExperimentRunner,
    _normalize_experiment_config_dict,
)

# DeepMIMO wrapper (expected to exist in your project)
try:
    from core.deepmimo_channel import DeepMIMOConfig, DeepMIMOChannelGenerator, HAS_DEEPMIMO
except Exception:
    HAS_DEEPMIMO = False
    DeepMIMOConfig = None
    DeepMIMOChannelGenerator = None


# ------------------------------
# Config
# ------------------------------

@dataclass
class DeepMIMOExperimentConfig(ExperimentConfig):
    """
    Extended experiment config with DeepMIMO support.

    Inherits all fields from ExperimentConfig and adds DeepMIMO-specific options.
    """

    # Channel source: 'synthetic' or 'deepmimo'
    channel_source: str = "synthetic"

    # DeepMIMO scenario + selection
    deepmimo_scenario: str = "asu_campus_3p5"
    deepmimo_active_bs: List[int] = field(default_factory=lambda: [0])

    # UE subsampling + cap for trimming (scenario dependent)
    deepmimo_user_subsampling: float = 1.0
    deepmimo_max_ue: int = 5000  # used to trim; not the total number of UEs in the scenario

    # DeepMIMO RF params
    deepmimo_bandwidth: float = 100e6  # Hz

    # DeepMIMO train/val split metadata (used by training scripts)
    deepmimo_split_mode: str = "random"  # 'random' ou 'geographic'
    deepmimo_split_val_frac: float = 0.2
    deepmimo_split_seed: int = 123

    # Antenna configuration for DeepMIMO (kept for backward-compat with scripts)
    bs_antenna_shape: Tuple[int, int, int] = (8, 4, 1)  # 32 elements default
    ue_antenna_shape: Tuple[int, int, int] = (1, 1, 1)

    @classmethod
    def from_yaml(cls, path: str) -> "DeepMIMOExperimentConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}

        data = _normalize_experiment_config_dict(data)

        # Convert antenna shape lists to tuples
        if "bs_antenna_shape" in data and isinstance(data["bs_antenna_shape"], list):
            data["bs_antenna_shape"] = tuple(data["bs_antenna_shape"])
        if "ue_antenna_shape" in data and isinstance(data["ue_antenna_shape"], list):
            data["ue_antenna_shape"] = tuple(data["ue_antenna_shape"])

        # Some users put ints/strings for active_bs; normalize to list[int]
        if "deepmimo_active_bs" in data and not isinstance(data["deepmimo_active_bs"], list):
            data["deepmimo_active_bs"] = [int(data["deepmimo_active_bs"])]

        return cls(**data)


# ------------------------------
# Runner
# ------------------------------

class DeepMIMOExperimentRunner(ExperimentRunner):
    """
    Extended runner with DeepMIMO channel support.
    """

    def __init__(self, config: DeepMIMOExperimentConfig, verbose: bool = True):
        super().__init__(config, verbose)
        self.config: DeepMIMOExperimentConfig = config
        self._deepmimo_generator: Optional["DeepMIMOChannelGenerator"] = None

        if self.config.channel_source.lower() == "deepmimo":
            self._init_deepmimo()

    def _init_deepmimo(self) -> None:
        """Initialize DeepMIMO channel generator (wrapper in core/deepmimo_channel.py)."""
        if not HAS_DEEPMIMO:
            raise ImportError(
                "DeepMIMO required but not available. "
                "Make sure deepmimo is installed and core/deepmimo_channel.py is present."
            )

        self._log(f"[DeepMIMO] Scenario: {self.config.deepmimo_scenario}")

        # Calcular max_users baseado em subsampling
        max_ue = max(1, int(self.config.deepmimo_max_ue))
        frac = float(self.config.deepmimo_user_subsampling)
        frac = min(max(frac, 0.0), 1.0)
        max_users = max(100, int(max_ue * frac))

        deepmimo_cfg = DeepMIMOConfig(
            scenario=self.config.deepmimo_scenario,
            Nr=int(self.config.Nr),
            Nt=int(self.config.Nt),
            Nf=int(self.config.Nf),
            bs_antenna_shape=self.config.bs_antenna_shape,
            ue_antenna_shape=self.config.ue_antenna_shape,
            bandwidth=float(self.config.deepmimo_bandwidth),
            max_users=max_users,
            los_only=True,  # Filtrar apenas usuários LOS
        )

        self._deepmimo_generator = DeepMIMOChannelGenerator(
            deepmimo_cfg,
            download_if_missing=True,
            verbose=self.verbose,
        )

        n_samples = getattr(self._deepmimo_generator, "n_samples", None)
        if n_samples is not None:
            self._log(f"[DeepMIMO] Available LOS users: {n_samples}")

    def _generate_channel(self, channel_config: ChannelConfig, seed: int) -> np.ndarray:
        """
        Generate channel from synthetic model or DeepMIMO.
        Returns:
            H: (Nr, Nt, Nf)
        """
        if self.config.channel_source.lower() == "deepmimo":
            if self._deepmimo_generator is None:
                raise RuntimeError("DeepMIMO generator not initialized.")

            H = self._deepmimo_generator.get_channel(seed=seed)

            # Safety: ensure the shape matches the experiment config.
            Nr, Nt, Nf = channel_config.shape
            if H.shape[0] < Nr or H.shape[1] < Nt or H.shape[2] < Nf:
                raise ValueError(
                    f"DeepMIMO channel tensor smaller than requested. "
                    f"Got {H.shape}, requested at least {(Nr, Nt, Nf)}."
                )
            return H[:Nr, :Nt, :Nf]

        # Synthetic channel
        return generate_mmwave_channel(channel_config, seed=seed)

    def _sample_channels_for_cov(self, channel_config: ChannelConfig, n_samples: int, seed: int) -> np.ndarray:
        """Gera amostras de canais para estimar covariância (DeepMIMO ou sintético)."""
        if self.config.channel_source.lower() == "deepmimo":
            if self._deepmimo_generator is None:
                raise RuntimeError("DeepMIMO generator not initialized.")
            return self._deepmimo_generator.get_batch(int(n_samples), base_seed=seed)

        return super()._sample_channels_for_cov(channel_config, n_samples, seed)

    def run_single(
        self,
        channel_config: ChannelConfig,
        pilot_ratio: float,
        snr_db: float,
        overrides: Dict[str, Any],
        seed: int,
    ) -> Dict[str, float]:
        """Execute one Monte Carlo realization."""
        H = self._generate_channel(channel_config, seed=seed)

        pilot_mask = PilotMask(
            shape=H.shape,
            pilot_ratio=float(pilot_ratio),
            seed=seed + 1,
            pattern=self.config.pilot_pattern,
        )

        Y = observe_channel(
            H,
            pilot_mask.mask,
            snr_db=float(snr_db),
            seed=seed + 2,
            snr_reference=self.config.snr_reference,
        )
        noise_var = compute_noise_variance(
            H=H,
            mask=pilot_mask.mask,
            snr_db=float(snr_db),
            snr_reference=self.config.snr_reference,
        )

        sel_overrides = self._select_rank_overrides(
            Y=Y,
            mask=pilot_mask.mask,
            base_overrides=overrides,
            seed=seed,
        )

        estimators = self._create_estimators(**sel_overrides)

        results: Dict[str, float] = {}
        for name, estimator in estimators.items():
            # Some estimators may accept oracle info; keep compatibility
            if name == "oracle":
                est = estimator.estimate(
                    Y,
                    pilot_mask.mask,
                    H_true=H,
                    snr_db=snr_db,
                    noise_var=noise_var,
                )
            else:
                est = estimator.estimate(
                    Y,
                    pilot_mask.mask,
                    seed=seed,
                    snr_db=snr_db,
                    noise_var=noise_var,
                )

            results[name] = est.nmse(H)

        return results

    def run(self) -> ExperimentResult:
        """Execute complete sweep experiment."""
        source = self.config.channel_source.lower()
        source_info = f"[{source.upper()}]"
        if source == "deepmimo":
            source_info += f" {self.config.deepmimo_scenario}"

        self._log(f"\n{'='*60}")
        self._log(f"Experiment: {self.config.name} {source_info}")
        self._log(f"Sweep: {self.config.sweep_var} = {self.config.sweep_values}")
        self._log(f"MC runs: {self.config.mc_runs}")
        self._log(f"{'='*60}\n")

        # Prepare output dict
        results: Dict[str, Dict[str, ExperimentStats]] = {m: {} for m in self.config.methods}

        for sweep_idx, sweep_val in enumerate(self.config.sweep_values):
            overrides: Dict[str, Any] = {}
            pilot_ratio = float(self.config.pilot_ratio)
            snr_db = float(self.config.snr_db)

            if self.config.sweep_var == "pilot_ratio":
                pilot_ratio = float(sweep_val)
            elif self.config.sweep_var == "snr":
                snr_db = float(sweep_val)
            elif self.config.sweep_var == "L_paths":
                overrides["L_paths"] = int(sweep_val)
            elif self.config.sweep_var == "ranks":
                s = int(sweep_val)
                overrides["ranks"] = (s, s, int(1.5 * s))

            channel_config = self._create_channel_config(**overrides)

            if "lmmse" in self.config.methods:
                lmmse_cov = self._estimate_lmmse_cov(
                    channel_config=channel_config,
                    seed=int(self.config.base_seed) + 777 * sweep_idx,
                )
                overrides = dict(overrides)
                overrides["lmmse_cov"] = lmmse_cov

            if "lmmse_oracle" in self.config.methods:
                lmmse_oracle_cov = self._estimate_lmmse_oracle_cov(
                    channel_config=channel_config,
                    seed=int(self.config.base_seed) + 877 * sweep_idx,
                )
                overrides = dict(overrides)
                overrides["lmmse_oracle_cov"] = lmmse_oracle_cov

            if "lmmse_kron" in self.config.methods:
                cov_pair = self._estimate_lmmse_cov_pair(
                    channel_config=channel_config,
                    seed=int(self.config.base_seed) + 977 * sweep_idx,
                )
                if cov_pair is not None:
                    cov_spatial, cov_freq = cov_pair
                    overrides = dict(overrides)
                    overrides["lmmse_cov_spatial"] = cov_spatial
                    overrides["lmmse_cov_freq"] = cov_freq

            stats = {m: ExperimentStats() for m in self.config.methods}

            for mc in range(int(self.config.mc_runs)):
                seed = int(self.config.base_seed) + 1000 * mc + sweep_idx

                mc_results = self.run_single(
                    channel_config=channel_config,
                    pilot_ratio=pilot_ratio,
                    snr_db=snr_db,
                    overrides=overrides,
                    seed=seed,
                )

                for method, nmse_val in mc_results.items():
                    stats[method].add(float(nmse_val))

            for method in self.config.methods:
                results[method][f"sweep_{sweep_idx}"] = stats[method]

            log_parts = [f"{self.config.sweep_var}={float(sweep_val):.3g}"]
            for method in self.config.methods:
                log_parts.append(f"{method}: {stats[method].mean:.4e} ± {stats[method].std:.4e}")
            self._log(" | ".join(log_parts))

        exp_result = ExperimentResult(
            config=self.config,
            sweep_values=list(self.config.sweep_values),
            results=results,
        )

        if bool(self.config.save_results):
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.config.name}_{timestamp}.json"
            exp_result.save(str(output_dir / filename))
            self._log(f"\nResults saved to: {output_dir / filename}")

            if getattr(self.config, "plot_results", False):
                try:
                    from experiments.plotting import load_and_plot_results
                    load_and_plot_results(
                        str(output_dir / filename),
                        save_dir=str(output_dir),
                        show=False,
                    )
                    self._log(f"Plot saved to: {output_dir / (self.config.name + '_nmse.png')}")
                except Exception as e:
                    self._log(f"[plot] Failed to generate plot: {e}")

        return exp_result


# ------------------------------
# Convenience functions
# ------------------------------

def run_deepmimo_experiment(config_path: str, verbose: bool = True) -> ExperimentResult:
    """Run experiment from YAML config file (auto-detects channel source)."""
    cfg = DeepMIMOExperimentConfig.from_yaml(config_path)
    runner = DeepMIMOExperimentRunner(cfg, verbose=verbose)
    return runner.run()


def compare_synthetic_vs_deepmimo(
    base_config: Dict[str, Any],
    deepmimo_scenario: str = "asu_campus_3p5",
    verbose: bool = True,
) -> Dict[str, ExperimentResult]:
    """
    Run same experiment on both synthetic and DeepMIMO channels.
    Returns dict with keys {'synthetic', 'deepmimo'} (deepmimo only if available).
    """
    out: Dict[str, ExperimentResult] = {}

    if verbose:
        print("\n" + "=" * 60)
        print("Running SYNTHETIC channel experiment")
        print("=" * 60)

    cfg_syn = DeepMIMOExperimentConfig(**base_config, channel_source="synthetic",
                                       name=base_config.get("name", "exp") + "_synthetic")
    out["synthetic"] = DeepMIMOExperimentRunner(cfg_syn, verbose=verbose).run()

    if HAS_DEEPMIMO:
        if verbose:
            print("\n" + "=" * 60)
            print(f"Running DEEPMIMO ({deepmimo_scenario}) experiment")
            print("=" * 60)

        cfg_dm = DeepMIMOExperimentConfig(
            **base_config,
            channel_source="deepmimo",
            deepmimo_scenario=deepmimo_scenario,
            name=base_config.get("name", "exp") + "_deepmimo",
        )
        out["deepmimo"] = DeepMIMOExperimentRunner(cfg_dm, verbose=verbose).run()
    else:
        if verbose:
            print("\n[WARNING] DeepMIMO not available, skipping DeepMIMO run")

    return out


# ------------------------------
# Quick test
# ------------------------------

if __name__ == "__main__":
    print("Testing DeepMIMO Runner...")

    test_config = {
        "name": "test_deepmimo_runner",
        "Nr": 16,
        "Nt": 16,
        "Nf": 64,
        "L_paths": 5,
        "methods": ["ls", "tucker"],
        "tucker_ranks": (4, 4, 6),
        "sweep_var": "snr",
        "sweep_values": [0, 10, 20],
        "pilot_ratio": 0.1,
        "snr_db": 10.0,
        "mc_runs": 3,
        "save_results": False,
        # Backward-compat fields sometimes passed by scripts:
        "bs_antenna_shape": (8, 2, 1),
        "ue_antenna_shape": (1, 1, 1),
    }

    # Synthetic quick run (always)
    cfg = DeepMIMOExperimentConfig(**test_config, channel_source="synthetic")
    DeepMIMOExperimentRunner(cfg, verbose=True).run()
    print("\n✓ Synthetic test completed successfully!")

    # Optional DeepMIMO quick run
    if HAS_DEEPMIMO:
        cfg_dm = DeepMIMOExperimentConfig(
            **test_config,
            channel_source="deepmimo",
            deepmimo_scenario="asu_campus_3p5",
            deepmimo_active_bs=[0],
            deepmimo_user_subsampling=0.1,
            deepmimo_max_ue=2000,
        )
        DeepMIMOExperimentRunner(cfg_dm, verbose=True).run()
        print("\n✓ DeepMIMO test completed successfully!")
    else:
        print("\n(DeepMIMO not available; skipped DeepMIMO test.)")
