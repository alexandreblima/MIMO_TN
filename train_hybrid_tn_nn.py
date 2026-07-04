#!/usr/bin/env python3
"""
train_hybrid_tn_nn.py
Train hybrid tensor-neural model on synthetic channels and save checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import numpy as np

from core.channel import ChannelConfig
from experiments.runner import ExperimentConfig
from core.hybrid_tn_nn import (
    HybridTrainingConfig,
    HybridEstimatorConfig,
    SyntheticChannelDataset,
    DeepMIMOChannelDataset,
    build_residual_unet,
    train_hybrid_model,
    save_hybrid_checkpoint,
    load_hybrid_checkpoint,
    get_mps_device,
)
from torch.utils.data import DataLoader


def _build_user_split(n_users: int, mode: str, val_frac: float, seed: int):
    if n_users <= 1:
        idx = np.arange(max(1, n_users), dtype=np.int64)
        return idx, idx

    val_frac = float(np.clip(val_frac, 0.0, 0.95))
    n_val = int(round(val_frac * n_users))
    n_val = max(1, min(n_val, n_users - 1))
    mode = str(mode).lower()

    if mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_users)
        val_idx = np.sort(perm[:n_val])
        train_idx = np.sort(perm[n_val:])
        return train_idx, val_idx

    if mode == "geographic":
        split = n_users - n_val
        train_idx = np.arange(0, split, dtype=np.int64)
        val_idx = np.arange(split, n_users, dtype=np.int64)
        return train_idx, val_idx

    raise ValueError(f"Invalid split mode: {mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train hybrid TN-NN model (synthetic or DeepMIMO).")
    default_train_samples = 200
    default_val_samples = 50
    default_epochs = 20
    default_base_channels = 16
    default_pilot_loss_weight = 0.0
    default_include_low_rank_input = False

    parser.add_argument("--config", type=str, default=None, help="YAML config (e.g., configs/exp1_pilots.yaml)")
    parser.add_argument("--channel-source", type=str, default=None, choices=["synthetic", "deepmimo"])
    parser.add_argument("--train-samples", type=int, default=default_train_samples, help="Number of training samples")
    parser.add_argument("--val-samples", type=int, default=default_val_samples, help="Number of validation samples")
    parser.add_argument("--epochs", type=int, default=default_epochs, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=default_base_channels)
    parser.add_argument("--include-mask", action="store_true")
    parser.add_argument("--include-low-rank-input", action="store_true", default=default_include_low_rank_input)
    parser.add_argument("--pilot-ratios", type=float, nargs="+", default=None, help="List of pilot ratios to sample")
    parser.add_argument("--pilot-ratio-range", type=float, nargs=2, default=None, help="Min/max pilot ratio")
    parser.add_argument("--snr-dbs", type=float, nargs="+", default=None, help="List of SNRs (dB) to sample")
    parser.add_argument("--snr-db-range", type=float, nargs=2, default=None, help="Min/max SNR (dB)")
    parser.add_argument("--snr-reference", type=str, default=None, choices=["global", "observed"])
    parser.add_argument("--pilot-loss-weight", type=float, default=default_pilot_loss_weight, help="Weight for pilot consistency loss")
    parser.add_argument(
        "--low-rank-method",
        type=str,
        default="tucker",
        choices=["tucker", "cp", "riemannian_vandermonde"],
    )
    parser.add_argument("--tucker-ranks", type=int, nargs=3, default=[4, 4, 4])
    parser.add_argument("--cp-rank", type=int, default=5)
    parser.add_argument("--cp-method", type=str, default="projection", choices=["projection", "weighted", "wopt"])
    parser.add_argument("--tucker-iters", type=int, default=20)
    parser.add_argument("--cp-iters", type=int, default=30)
    parser.add_argument("--cp-als-iters", type=int, default=10)
    parser.add_argument("--rv-stage1-iters", type=int, default=120)
    parser.add_argument("--rv-stage2-iters", type=int, default=80)
    parser.add_argument("--rv-lr-stage1", type=float, default=1e-3)
    parser.add_argument("--rv-lr-stage2", type=float, default=1e-4)
    parser.add_argument("--rv-lambda-reg", type=float, default=1e-4)
    parser.add_argument("--rv-tol", type=float, default=1e-6)
    parser.add_argument("--rv-line-search", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--residual-scale-mode", type=str, default="none", choices=["none", "pilot_ls"])
    parser.add_argument("--residual-scale-min", type=float, default=0.0)
    parser.add_argument("--residual-scale-max", type=float, default=2.0)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--save", type=str, default="results/hybrid_tn_nn.pt")
    parser.add_argument("--baseline-strong", action="store_true", help="Preset stronger training defaults")
    parser.add_argument("--init-from", type=str, default=None, help="Initialize from checkpoint .pt")
    parser.add_argument("--resume-history", action="store_true", help="Append history from init checkpoint")

    # DeepMIMO options (used if channel_source=deepmimo)
    parser.add_argument("--deepmimo-scenario", type=str, default="asu_campus_3p5")
    parser.add_argument("--deepmimo-active-bs", type=int, nargs="+", default=[0])
    parser.add_argument("--deepmimo-user-subsampling", type=float, default=0.1)
    parser.add_argument("--deepmimo-max-ue", type=int, default=5000)
    parser.add_argument("--deepmimo-bandwidth", type=float, default=50.0e6)
    parser.add_argument("--bs-antenna-shape", type=int, nargs=3, default=[8, 4, 1])
    parser.add_argument("--ue-antenna-shape", type=int, nargs=3, default=[4, 4, 1])
    parser.add_argument("--deepmimo-split-mode", type=str, default=None, choices=["random", "geographic"])
    parser.add_argument("--deepmimo-split-val-frac", type=float, default=None)
    parser.add_argument("--deepmimo-split-seed", type=int, default=None)

    args = parser.parse_args()

    if args.baseline_strong:
        if args.train_samples == default_train_samples:
            args.train_samples = 1500
        if args.val_samples == default_val_samples:
            args.val_samples = 300
        if args.epochs == default_epochs:
            args.epochs = 25
        if args.base_channels == default_base_channels:
            args.base_channels = 16
        if args.pilot_loss_weight == default_pilot_loss_weight:
            args.pilot_loss_weight = 0.1
        if args.include_low_rank_input == default_include_low_rank_input:
            args.include_low_rank_input = True
        if args.pilot_ratios is None and args.pilot_ratio_range is None:
            args.pilot_ratio_range = [0.05, 0.2]
        if args.snr_dbs is None and args.snr_db_range is None:
            args.snr_db_range = [0.0, 20.0]

    init_ckpt = None
    if args.init_from:
        init_ckpt = load_hybrid_checkpoint(args.init_from)
        ckpt_in_ch = int(init_ckpt.get("model_in_channels", 2))
        ckpt_base = int(init_ckpt.get("model_base_channels", args.base_channels))
        ckpt_mask = ckpt_in_ch in (3, 5)
        ckpt_low_rank = ckpt_in_ch in (4, 5)
        if ckpt_in_ch not in (2, 3, 4, 5):
            print(f"Warning: unexpected checkpoint in_channels={ckpt_in_ch}; keeping CLI input flags.")
        elif (bool(args.include_mask) != ckpt_mask) or (bool(args.include_low_rank_input) != ckpt_low_rank):
            print("Warning: overriding include flags to match checkpoint in_channels.")
        args.include_mask = ckpt_mask
        args.include_low_rank_input = ckpt_low_rank
        args.base_channels = ckpt_base

    channel_source = args.channel_source
    if args.config:
        with open(args.config, "r") as f:
            raw_cfg = yaml.safe_load(f) or {}
        if channel_source is None:
            channel_source = str(raw_cfg.get("channel_source", "synthetic")).lower()

        if channel_source == "deepmimo":
            from experiments.runner_deepmimo import DeepMIMOExperimentConfig
            cfg = DeepMIMOExperimentConfig.from_yaml(args.config)
        else:
            cfg = ExperimentConfig.from_yaml(args.config)

        ch_cfg = ChannelConfig(
            Nr=cfg.Nr,
            Nt=cfg.Nt,
            Nf=cfg.Nf,
            L=cfg.L_paths,
            n_clusters=getattr(cfg, "n_clusters", None),
            rays_per_cluster=getattr(cfg, "rays_per_cluster", 1),
            ang_spread_deg=getattr(cfg, "ang_spread_deg", 0.0),
            delay_spread=getattr(cfg, "delay_spread", 0.0),
        )
        pilot_ratio = cfg.pilot_ratio
        snr_db = cfg.snr_db
        snr_reference = str(args.snr_reference or getattr(cfg, "snr_reference", "global")).lower()
        pilot_pattern = cfg.pilot_pattern
        base_seed = cfg.base_seed
    else:
        channel_source = channel_source or "synthetic"
        ch_cfg = ChannelConfig(Nr=32, Nt=32, Nf=64, L=5)
        pilot_ratio = 0.08
        snr_db = 10.0
        snr_reference = str(args.snr_reference or "global").lower()
        pilot_pattern = "random"
        base_seed = 42

    device = get_mps_device()

    if channel_source == "deepmimo":
        from core.deepmimo_channel import DeepMIMOConfig, DeepMIMOChannelGenerator

        if args.config:
            scenario = cfg.deepmimo_scenario
            active_bs = cfg.deepmimo_active_bs
            user_subsampling = cfg.deepmimo_user_subsampling
            max_ue = cfg.deepmimo_max_ue
            bandwidth = float(cfg.deepmimo_bandwidth)
            bs_shape = tuple(cfg.bs_antenna_shape)
            ue_shape = tuple(cfg.ue_antenna_shape)
        else:
            scenario = args.deepmimo_scenario
            active_bs = args.deepmimo_active_bs
            user_subsampling = args.deepmimo_user_subsampling
            max_ue = args.deepmimo_max_ue
            bandwidth = float(args.deepmimo_bandwidth)
            bs_shape = tuple(args.bs_antenna_shape)
            ue_shape = tuple(args.ue_antenna_shape)

        frac = min(max(float(user_subsampling), 0.0), 1.0)
        max_users = max(100, int(max_ue * frac))

        deepmimo_cfg = DeepMIMOConfig(
            scenario=scenario,
            Nr=ch_cfg.Nr,
            Nt=ch_cfg.Nt,
            Nf=ch_cfg.Nf,
            bs_antenna_shape=bs_shape,
            ue_antenna_shape=ue_shape,
            bandwidth=bandwidth,
            max_users=max_users,
            los_only=True,
            active_bs=active_bs,
        )

        generator = DeepMIMOChannelGenerator(deepmimo_cfg, download_if_missing=True, verbose=True)

        if args.config:
            split_mode = args.deepmimo_split_mode or getattr(cfg, "deepmimo_split_mode", "random")
            split_val_frac = (
                float(args.deepmimo_split_val_frac)
                if args.deepmimo_split_val_frac is not None
                else float(getattr(cfg, "deepmimo_split_val_frac", 0.2))
            )
            split_seed = (
                int(args.deepmimo_split_seed)
                if args.deepmimo_split_seed is not None
                else int(getattr(cfg, "deepmimo_split_seed", base_seed + 123))
            )
        else:
            split_mode = args.deepmimo_split_mode or "random"
            split_val_frac = float(args.deepmimo_split_val_frac if args.deepmimo_split_val_frac is not None else 0.2)
            split_seed = int(args.deepmimo_split_seed if args.deepmimo_split_seed is not None else 123)

        train_user_idx, val_user_idx = _build_user_split(
            int(generator.n_samples),
            mode=split_mode,
            val_frac=split_val_frac,
            seed=split_seed,
        )
        print(
            f"[DeepMIMO split] mode={split_mode}, val_frac={split_val_frac:.3f}, "
            f"train_users={len(train_user_idx)}, val_users={len(val_user_idx)}"
        )

        train_ds = DeepMIMOChannelDataset(
            args.train_samples,
            deepmimo_cfg,
            pilot_ratio=pilot_ratio,
            snr_db=snr_db,
            snr_reference=snr_reference,
            pilot_pattern=pilot_pattern,
            base_seed=base_seed,
            pilot_ratio_values=args.pilot_ratios,
            pilot_ratio_range=tuple(args.pilot_ratio_range) if args.pilot_ratio_range else None,
            snr_db_values=args.snr_dbs,
            snr_db_range=tuple(args.snr_db_range) if args.snr_db_range else None,
            user_indices=train_user_idx.tolist(),
            generator=generator,
        )
        val_ds = DeepMIMOChannelDataset(
            args.val_samples,
            deepmimo_cfg,
            pilot_ratio=pilot_ratio,
            snr_db=snr_db,
            snr_reference=snr_reference,
            pilot_pattern=pilot_pattern,
            base_seed=base_seed + 1000,
            pilot_ratio_values=args.pilot_ratios,
            pilot_ratio_range=tuple(args.pilot_ratio_range) if args.pilot_ratio_range else None,
            snr_db_values=args.snr_dbs,
            snr_db_range=tuple(args.snr_db_range) if args.snr_db_range else None,
            user_indices=val_user_idx.tolist(),
            generator=generator,
            verbose=False,
        )
    else:
        train_ds = SyntheticChannelDataset(
            args.train_samples,
            ch_cfg,
            pilot_ratio=pilot_ratio,
            snr_db=snr_db,
            snr_reference=snr_reference,
            pilot_pattern=pilot_pattern,
            base_seed=base_seed,
            pilot_ratio_values=args.pilot_ratios,
            pilot_ratio_range=tuple(args.pilot_ratio_range) if args.pilot_ratio_range else None,
            snr_db_values=args.snr_dbs,
            snr_db_range=tuple(args.snr_db_range) if args.snr_db_range else None,
        )
        val_ds = SyntheticChannelDataset(
            args.val_samples,
            ch_cfg,
            pilot_ratio=pilot_ratio,
            snr_db=snr_db,
            snr_reference=snr_reference,
            pilot_pattern=pilot_pattern,
            base_seed=base_seed + 1000,
            pilot_ratio_values=args.pilot_ratios,
            pilot_ratio_range=tuple(args.pilot_ratio_range) if args.pilot_ratio_range else None,
            snr_db_values=args.snr_dbs,
            snr_db_range=tuple(args.snr_db_range) if args.snr_db_range else None,
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    train_cfg = HybridTrainingConfig(
        low_rank_method=args.low_rank_method,
        tucker_ranks=tuple(args.tucker_ranks),
        cp_rank=args.cp_rank,
        cp_method=args.cp_method,
        tucker_iters=args.tucker_iters,
        cp_iters=args.cp_iters,
        cp_als_iters=args.cp_als_iters,
        rv_stage1_iters=args.rv_stage1_iters,
        rv_stage2_iters=args.rv_stage2_iters,
        rv_lr_stage1=float(args.rv_lr_stage1),
        rv_lr_stage2=float(args.rv_lr_stage2),
        rv_lambda_reg=float(args.rv_lambda_reg),
        rv_tol=float(args.rv_tol),
        rv_line_search=bool(args.rv_line_search),
        base_seed=int(base_seed),
        pilot_loss_weight=args.pilot_loss_weight,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        include_mask=args.include_mask,
        include_low_rank_input=args.include_low_rank_input,
        residual_scale_mode=args.residual_scale_mode,
        residual_scale_min=float(args.residual_scale_min),
        residual_scale_max=float(args.residual_scale_max),
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=float(args.early_stop_min_delta),
        device=device,
    )

    in_ch = 2 + (2 if args.include_low_rank_input else 0) + (1 if args.include_mask else 0)
    model = build_residual_unet(in_channels=in_ch, base_channels=args.base_channels)
    if init_ckpt is not None:
        model.load_state_dict(init_ckpt["model_state"])
        print(f"Loaded checkpoint: {args.init_from}")

    history = train_hybrid_model(model, train_loader, val_loader, train_cfg)
    if init_ckpt is not None and args.resume_history:
        old_hist = init_ckpt.get("history", {}) or {}
        merged = {}
        for key, vals in history.items():
            old_vals = old_hist.get(key, [])
            if isinstance(old_vals, list) and isinstance(vals, list):
                merged[key] = old_vals + vals
            else:
                merged[key] = vals
        history = merged

    est_cfg = HybridEstimatorConfig(
        low_rank_method=args.low_rank_method,
        tucker_ranks=tuple(args.tucker_ranks),
        cp_rank=args.cp_rank,
        cp_method=args.cp_method,
        tucker_iters=args.tucker_iters,
        cp_iters=args.cp_iters,
        cp_als_iters=args.cp_als_iters,
        rv_stage1_iters=args.rv_stage1_iters,
        rv_stage2_iters=args.rv_stage2_iters,
        rv_lr_stage1=float(args.rv_lr_stage1),
        rv_lr_stage2=float(args.rv_lr_stage2),
        rv_lambda_reg=float(args.rv_lambda_reg),
        rv_tol=float(args.rv_tol),
        rv_line_search=bool(args.rv_line_search),
        base_seed=int(base_seed),
        include_mask=args.include_mask,
        include_low_rank_input=args.include_low_rank_input,
        residual_scale_mode=args.residual_scale_mode,
        residual_scale_min=float(args.residual_scale_min),
        residual_scale_max=float(args.residual_scale_max),
        device=device,
    )

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_hybrid_checkpoint(
        str(save_path),
        model,
        in_channels=in_ch,
        base_channels=args.base_channels,
        train_cfg=train_cfg,
        estimator_cfg=est_cfg,
        history=history,
    )

    print(f"Saved model: {save_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
