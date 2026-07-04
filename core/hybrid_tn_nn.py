#!/usr/bin/env python3
"""
core/hybrid_tn_nn.py
Hybrid tensor-neural architecture for MIMO channel estimation.

Pipeline:
  1) Low-rank approximation via Tucker/CP/Riemannian-Vandermonde on observed tensor.
  2) Residual learning via 3D CNN.
  3) Hybrid estimate = low-rank + NN residual.

Complex handling: real/imag are treated as separate channels.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from .channel import ChannelConfig, PilotMask, observe_channel, generate_mmwave_channel
from .tensor_ops_torch import (
    get_device,
    to_torch,
    to_numpy,
    tucker_completion_torch,
    cp_completion_torch,
)
from .tensor_ops import cp_weighted_als, cp_reconstruct
from .tucker_completion import riemannian_vandermonde_tucker_completion

# Optional tensorly (for alternative decompositions)
try:
    import tensorly as tl  # type: ignore
    from tensorly.decomposition import tucker as tl_tucker  # type: ignore
    from tensorly.decomposition import parafac as tl_parafac  # type: ignore
    tl.set_backend("pytorch")
    TENSORLY_AVAILABLE = True
except Exception:
    TENSORLY_AVAILABLE = False


# =============================================================================
# Device helpers
# =============================================================================

def get_mps_device() -> torch.device:
    """Prefer MPS on Apple Silicon; fall back if unavailable."""
    force_cpu = str(os.environ.get("MIMO_TN_FORCE_CPU", "0")).strip().lower()
    if force_cpu in {"1", "true", "yes", "on"}:
        return torch.device("cpu")

    if torch.backends.mps.is_available():
        try:
            _ = torch.zeros(1, device=torch.device("mps"))
            return torch.device("mps")
        except Exception as exc:
            warnings.warn(f"MPS reported available but failed to initialize ({exc}); falling back.")
    if torch.cuda.is_available():
        return torch.device("cuda")
    warnings.warn("MPS not available; falling back to CPU.")
    return torch.device("cpu")


# =============================================================================
# Complex <-> channels
# =============================================================================

def complex_to_channels(x: torch.Tensor) -> torch.Tensor:
    """Complex -> real/imag channels. Supports (Nr,Nt,Nf) or (B,Nr,Nt,Nf)."""
    if x.dim() == 3:
        return torch.stack([x.real, x.imag], dim=0)
    if x.dim() == 4:
        return torch.stack([x.real, x.imag], dim=1)
    raise ValueError(f"Unexpected tensor shape for complex input: {tuple(x.shape)}")


def channels_to_complex(x: torch.Tensor) -> torch.Tensor:
    """Channels -> complex. Supports (2,Nr,Nt,Nf) or (B,2,Nr,Nt,Nf)."""
    if x.dim() == 4:
        return x[0] + 1j * x[1]
    if x.dim() == 5:
        return x[:, 0] + 1j * x[:, 1]
    raise ValueError(f"Unexpected tensor shape for channel input: {tuple(x.shape)}")


def build_input_channels(
    Y: torch.Tensor,
    mask: torch.Tensor,
    include_mask: bool = False,
    *,
    H_lr: Optional[torch.Tensor] = None,
    include_low_rank: bool = False,
) -> torch.Tensor:
    """Prepare NN input with real/imag (and optional low-rank/mask) channels."""
    chans = [complex_to_channels(Y)]
    if include_low_rank:
        if H_lr is None:
            raise ValueError("H_lr must be provided when include_low_rank=True.")
        if H_lr.shape != Y.shape:
            raise ValueError(
                f"H_lr shape {tuple(H_lr.shape)} does not match Y shape {tuple(Y.shape)}."
            )
        chans.append(complex_to_channels(H_lr))
    if include_mask:
        if mask.dim() == 3:
            mask_c = mask.unsqueeze(0)
        elif mask.dim() == 4:
            mask_c = mask.unsqueeze(1)
        else:
            raise ValueError(f"Unexpected mask shape: {tuple(mask.shape)}")
        chans.append(mask_c.to(Y.real.dtype))
    return torch.cat(chans, dim=1 if Y.dim() == 4 else 0)


def _expected_input_channels(include_mask: bool, include_low_rank: bool) -> int:
    return 2 + (2 if include_low_rank else 0) + (1 if include_mask else 0)


def _infer_input_flags_from_channels(in_channels: int) -> Optional[Tuple[bool, bool]]:
    mapping = {
        2: (False, False),  # Y only
        3: (True, False),   # Y + mask
        4: (False, True),   # Y + H_lr
        5: (True, True),    # Y + H_lr + mask
    }
    return mapping.get(int(in_channels))


def _get_model_in_channels(model: nn.Module) -> Optional[int]:
    enc1 = getattr(model, "enc1", None)
    if isinstance(enc1, nn.Sequential) and len(enc1) > 0 and hasattr(enc1[0], "in_channels"):
        return int(enc1[0].in_channels)
    in_conv = getattr(model, "in_conv", None)
    if in_conv is not None and hasattr(in_conv, "in_channels"):
        return int(in_conv.in_channels)
    return None


# =============================================================================
# Low-rank approximation
# =============================================================================

def tucker_low_rank(
    Y: torch.Tensor,
    mask: torch.Tensor,
    ranks: Tuple[int, int, int],
    n_iters: int = 20,
    tol: float = 1e-6,
    use_tensorly: bool = False,
) -> torch.Tensor:
    """
    Tucker completion on observed tensor.
    Uses tensorly if requested and available; otherwise uses torch AP completion.
    """
    if use_tensorly and TENSORLY_AVAILABLE:
        # Tensorly does not handle masking directly; use zero-fill + projection step.
        Y0 = Y.clone()
        core, factors = tl_tucker(Y0, ranks=ranks, init="svd")
        X = tl.tucker_to_tensor((core, factors))
        X[mask] = Y[mask]
        return X

    return tucker_completion_torch(Y, mask, ranks, n_iters=n_iters, tol=tol)


def cp_low_rank(
    Y: torch.Tensor,
    mask: torch.Tensor,
    rank: int,
    n_iters: int = 30,
    als_iters: int = 10,
    method: str = "projection",
    tol: float = 1e-6,
    base_seed: int = 42,
    use_tensorly: bool = False,
) -> torch.Tensor:
    """
    CP completion on observed tensor.
    Uses tensorly if requested and available; otherwise uses torch AP completion.
    """
    method = str(method).lower()

    if use_tensorly and TENSORLY_AVAILABLE and method == "projection":
        Y0 = Y.clone()
        weights, factors = tl_parafac(Y0, rank=rank, init="svd")
        X = tl.cp_to_tensor((weights, factors))
        X[mask] = Y[mask]
        return X

    if method in {"weighted", "wopt"}:
        y_np = to_numpy(Y)
        w_np = to_numpy(mask).astype(np.float32)
        decomp = cp_weighted_als(
            Y=y_np,
            W=w_np,
            rank=rank,
            n_iters=n_iters,
            tol=tol,
            seed=int(base_seed),
            verbose=False,
        )
        return to_torch(cp_reconstruct(decomp), device=Y.device)

    if method != "projection":
        raise ValueError(f"Unknown CP method for Tensor-NN low-rank stage: {method}")

    return cp_completion_torch(Y, mask, rank, n_iters=n_iters, als_iters=als_iters, tol=tol)


def riemannian_vandermonde_low_rank(
    Y: torch.Tensor,
    mask: torch.Tensor,
    ranks: Tuple[int, int, int] = (4, 4, 4),
    stage1_iters: int = 120,
    stage2_iters: int = 80,
    lr_stage1: float = 1e-3,
    lr_stage2: float = 1e-4,
    lambda_reg: float = 1e-4,
    tol: float = 1e-6,
    line_search: bool = True,
    base_seed: int = 42,
) -> torch.Tensor:
    """
    Two-stage low-rank completion:
      1) Vandermonde-structured Tucker warm start
      2) Riemannian Tucker refinement
    """
    y_np = to_numpy(Y)
    mask_np = to_numpy(mask).astype(bool)
    Nr, Nt, Nf = y_np.shape
    x_np, _ = riemannian_vandermonde_tucker_completion(
        y_obs=y_np,
        mask=mask_np,
        Nr=Nr,
        Nt=Nt,
        Nf=Nf,
        ranks=ranks,
        stage1_iters=stage1_iters,
        stage2_iters=stage2_iters,
        lr_stage1=lr_stage1,
        lr_stage2=lr_stage2,
        lambda_reg=lambda_reg,
        tol=tol,
        base_seed=base_seed,
        stage2_line_search=line_search,
    )
    return to_torch(x_np, device=Y.device)


def low_rank_approx(
    Y: torch.Tensor,
    mask: torch.Tensor,
    method: str = "tucker",
    ranks: Tuple[int, int, int] = (4, 4, 4),
    cp_rank: int = 5,
    tucker_iters: int = 20,
    cp_iters: int = 30,
    cp_als_iters: int = 10,
    cp_method: str = "projection",
    rv_stage1_iters: int = 120,
    rv_stage2_iters: int = 80,
    rv_lr_stage1: float = 1e-3,
    rv_lr_stage2: float = 1e-4,
    rv_lambda_reg: float = 1e-4,
    rv_tol: float = 1e-6,
    rv_line_search: bool = True,
    base_seed: int = 42,
    use_tensorly: bool = False,
) -> torch.Tensor:
    method = method.lower()
    if method == "tucker":
        return tucker_low_rank(
            Y,
            mask,
            ranks=ranks,
            n_iters=tucker_iters,
            use_tensorly=use_tensorly,
        )
    if method == "cp":
        return cp_low_rank(
            Y,
            mask,
            rank=cp_rank,
            n_iters=cp_iters,
            als_iters=cp_als_iters,
            method=cp_method,
            use_tensorly=use_tensorly,
            base_seed=base_seed,
        )
    if method == "riemannian_vandermonde":
        return riemannian_vandermonde_low_rank(
            Y,
            mask,
            ranks=ranks,
            stage1_iters=rv_stage1_iters,
            stage2_iters=rv_stage2_iters,
            lr_stage1=rv_lr_stage1,
            lr_stage2=rv_lr_stage2,
            lambda_reg=rv_lambda_reg,
            tol=rv_tol,
            line_search=rv_line_search,
            base_seed=base_seed,
        )
    raise ValueError(f"Unknown low-rank method: {method}")


def _ensure_torch(x, device: torch.device, *, force_complex: bool = False) -> torch.Tensor:
    if torch.is_tensor(x):
        t = x.to(device)
    else:
        t = to_torch(x, device=device)
    if force_complex and not t.is_complex():
        t = t.to(torch.complex64)
    return t


def _low_rank_batch(
    Y: torch.Tensor,
    mask: torch.Tensor,
    cfg: HybridTrainingConfig | HybridEstimatorConfig,
) -> torch.Tensor:
    # Run low-rank completion on CPU to avoid complex dtype limitations on MPS
    if Y.device.type != "cpu":
        Y_cpu = Y.detach().cpu()
        mask_cpu = mask.detach().cpu()
    else:
        Y_cpu = Y
        mask_cpu = mask

    if Y_cpu.dim() == 3:
        out = low_rank_approx(
            Y_cpu,
            mask_cpu,
            method=cfg.low_rank_method,
            ranks=cfg.tucker_ranks,
            cp_rank=cfg.cp_rank,
            tucker_iters=getattr(cfg, "tucker_iters", 20),
            cp_iters=getattr(cfg, "cp_iters", 30),
            cp_als_iters=getattr(cfg, "cp_als_iters", 10),
            cp_method=getattr(cfg, "cp_method", "projection"),
            rv_stage1_iters=getattr(cfg, "rv_stage1_iters", 120),
            rv_stage2_iters=getattr(cfg, "rv_stage2_iters", 80),
            rv_lr_stage1=getattr(cfg, "rv_lr_stage1", 1e-3),
            rv_lr_stage2=getattr(cfg, "rv_lr_stage2", 1e-4),
            rv_lambda_reg=getattr(cfg, "rv_lambda_reg", 1e-4),
            rv_tol=getattr(cfg, "rv_tol", 1e-6),
            rv_line_search=getattr(cfg, "rv_line_search", True),
            base_seed=getattr(cfg, "base_seed", 42),
            use_tensorly=cfg.use_tensorly,
        )
        return out.to(Y.device)
    if Y_cpu.dim() != 4:
        raise ValueError(f"Unexpected Y shape: {tuple(Y.shape)}")
    outs = []
    for b in range(Y_cpu.shape[0]):
        outs.append(
            low_rank_approx(
                Y_cpu[b],
                mask_cpu[b],
                method=cfg.low_rank_method,
                ranks=cfg.tucker_ranks,
                cp_rank=cfg.cp_rank,
                tucker_iters=getattr(cfg, "tucker_iters", 20),
                cp_iters=getattr(cfg, "cp_iters", 30),
                cp_als_iters=getattr(cfg, "cp_als_iters", 10),
                cp_method=getattr(cfg, "cp_method", "projection"),
                rv_stage1_iters=getattr(cfg, "rv_stage1_iters", 120),
                rv_stage2_iters=getattr(cfg, "rv_stage2_iters", 80),
                rv_lr_stage1=getattr(cfg, "rv_lr_stage1", 1e-3),
                rv_lr_stage2=getattr(cfg, "rv_lr_stage2", 1e-4),
                rv_lambda_reg=getattr(cfg, "rv_lambda_reg", 1e-4),
                rv_tol=getattr(cfg, "rv_tol", 1e-6),
                rv_line_search=getattr(cfg, "rv_line_search", True),
                base_seed=getattr(cfg, "base_seed", 42),
                use_tensorly=cfg.use_tensorly,
            )
        )
    return torch.stack(outs, dim=0).to(Y.device)


# =============================================================================
# Neural network
# =============================================================================

class Residual3DUNet(nn.Module):
    """Lightweight 3D U-Net style model for residual prediction."""

    def __init__(self, in_channels: int = 2, base_channels: int = 16):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.Conv3d(base_channels, base_channels * 2, kernel_size=2, stride=2)
        self.enc2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.up1 = nn.ConvTranspose3d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        u1 = self.up1(e2)
        # align shapes in case of odd dimensions
        if u1.shape[-3:] != e1.shape[-3:]:
            u1 = nn.functional.interpolate(u1, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = torch.cat([u1, e1], dim=1)
        out = self.dec1(d1)
        return out


def build_residual_unet(in_channels: int, base_channels: int) -> Residual3DUNet:
    return Residual3DUNet(in_channels=in_channels, base_channels=base_channels)


# =============================================================================
# Dataset
# =============================================================================

def _sample_value(
    base: float,
    values: Optional[List[float]],
    value_range: Optional[Tuple[float, float]],
    rng: np.random.Generator,
) -> float:
    if values:
        return float(rng.choice(values))
    if value_range:
        low, high = value_range
        return float(rng.uniform(low, high))
    return float(base)


class SyntheticChannelDataset(Dataset):
    """On-the-fly synthetic dataset for quick training."""

    def __init__(
        self,
        n_samples: int,
        channel_config: ChannelConfig,
        pilot_ratio: float,
        snr_db: float,
        snr_reference: str = "global",
        pilot_pattern: str = "random",
        base_seed: int = 0,
        pilot_ratio_values: Optional[List[float]] = None,
        pilot_ratio_range: Optional[Tuple[float, float]] = None,
        snr_db_values: Optional[List[float]] = None,
        snr_db_range: Optional[Tuple[float, float]] = None,
    ):
        self.n_samples = n_samples
        self.channel_config = channel_config
        self.pilot_ratio = pilot_ratio
        self.snr_db = snr_db
        self.snr_reference = str(snr_reference).lower()
        self.pilot_pattern = pilot_pattern
        self.base_seed = base_seed
        self.pilot_ratio_values = pilot_ratio_values
        self.pilot_ratio_range = pilot_ratio_range
        self.snr_db_values = snr_db_values
        self.snr_db_range = snr_db_range

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        seed = self.base_seed + idx
        rng = np.random.default_rng(seed)
        pilot_ratio = _sample_value(self.pilot_ratio, self.pilot_ratio_values, self.pilot_ratio_range, rng)
        pilot_ratio = float(np.clip(pilot_ratio, 0.0, 1.0))
        snr_db = _sample_value(self.snr_db, self.snr_db_values, self.snr_db_range, rng)
        H = generate_mmwave_channel(self.channel_config, seed=seed)
        mask = PilotMask(
            shape=H.shape,
            pilot_ratio=pilot_ratio,
            seed=seed + 1,
            pattern=self.pilot_pattern,
        ).mask
        Y = observe_channel(
            H,
            mask,
            snr_db=snr_db,
            seed=seed + 2,
            snr_reference=self.snr_reference,
        )
        return H, Y, mask


class DeepMIMOChannelDataset(Dataset):
    """DeepMIMO dataset wrapper for training/inference."""

    def __init__(
        self,
        n_samples: int,
        deepmimo_cfg,
        pilot_ratio: float,
        snr_db: float,
        snr_reference: str = "global",
        pilot_pattern: str = "random",
        base_seed: int = 0,
        pilot_ratio_values: Optional[List[float]] = None,
        pilot_ratio_range: Optional[Tuple[float, float]] = None,
        snr_db_values: Optional[List[float]] = None,
        snr_db_range: Optional[Tuple[float, float]] = None,
        user_indices: Optional[List[int]] = None,
        download_if_missing: bool = True,
        verbose: bool = True,
        generator: Optional[object] = None,
    ):
        from .deepmimo_channel import DeepMIMOChannelGenerator, HAS_DEEPMIMO

        if not HAS_DEEPMIMO:
            raise ImportError("DeepMIMO not available. Install deepmimo in your env.")

        self.n_samples = n_samples
        self.deepmimo_cfg = deepmimo_cfg
        self.pilot_ratio = pilot_ratio
        self.snr_db = snr_db
        self.snr_reference = str(snr_reference).lower()
        self.pilot_pattern = pilot_pattern
        self.base_seed = base_seed
        self.pilot_ratio_values = pilot_ratio_values
        self.pilot_ratio_range = pilot_ratio_range
        self.snr_db_values = snr_db_values
        self.snr_db_range = snr_db_range
        self.user_indices = None
        if user_indices is not None:
            ui = np.asarray(user_indices, dtype=np.int64).ravel()
            if ui.size == 0:
                raise ValueError("user_indices for DeepMIMOChannelDataset cannot be empty.")
            self.user_indices = ui
        if generator is not None:
            self._gen = generator
        else:
            self._gen = DeepMIMOChannelGenerator(
                deepmimo_cfg,
                download_if_missing=download_if_missing,
                verbose=verbose,
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        seed = self.base_seed + idx
        rng = np.random.default_rng(seed)
        pilot_ratio = _sample_value(self.pilot_ratio, self.pilot_ratio_values, self.pilot_ratio_range, rng)
        pilot_ratio = float(np.clip(pilot_ratio, 0.0, 1.0))
        snr_db = _sample_value(self.snr_db, self.snr_db_values, self.snr_db_range, rng)
        if self.user_indices is None:
            H = self._gen.get_channel(seed=seed)
        else:
            ue_idx = int(self.user_indices[rng.integers(0, self.user_indices.size)])
            H = self._gen.get_channel(seed=seed, ue_idx=ue_idx)
        mask = PilotMask(
            shape=H.shape,
            pilot_ratio=pilot_ratio,
            seed=seed + 1,
            pattern=self.pilot_pattern,
        ).mask
        Y = observe_channel(
            H,
            mask,
            snr_db=snr_db,
            seed=seed + 2,
            snr_reference=self.snr_reference,
        )
        return H, Y, mask


# =============================================================================
# Training / evaluation
# =============================================================================

@dataclass
class HybridTrainingConfig:
    low_rank_method: str = "tucker"
    tucker_ranks: Tuple[int, int, int] = (4, 4, 4)
    cp_rank: int = 5
    tucker_iters: int = 20
    cp_iters: int = 30
    cp_als_iters: int = 10
    cp_method: str = "projection"
    rv_stage1_iters: int = 120
    rv_stage2_iters: int = 80
    rv_lr_stage1: float = 1e-3
    rv_lr_stage2: float = 1e-4
    rv_lambda_reg: float = 1e-4
    rv_tol: float = 1e-6
    rv_line_search: bool = True
    base_seed: int = 42
    pilot_loss_weight: float = 0.0
    lr: float = 1e-3
    epochs: int = 10
    batch_size: int = 2
    include_mask: bool = False
    include_low_rank_input: bool = False
    residual_scale_mode: str = "none"  # 'none' | 'pilot_ls'
    residual_scale_min: float = 0.0
    residual_scale_max: float = 2.0
    early_stop_patience: int = 0
    early_stop_min_delta: float = 0.0
    use_tensorly: bool = False
    device: Optional[torch.device] = None


def _pilot_ls_scale_single(
    pred_res: torch.Tensor,
    Y: torch.Tensor,
    H_lr: torch.Tensor,
    mask: torch.Tensor,
    scale_min: float,
    scale_max: float,
) -> float:
    m = mask.bool()
    if int(m.sum().item()) == 0:
        return 1.0

    r_pred = pred_res[m]
    denom = torch.sum(torch.abs(r_pred) ** 2).real
    if float(denom.item()) <= 1e-12:
        return 1.0

    r_obs = (Y - H_lr)[m]
    num = torch.sum(torch.conj(r_pred) * r_obs).real
    alpha = num / (denom + 1e-12)
    alpha = torch.clamp(alpha, min=float(scale_min), max=float(scale_max))
    return float(alpha.item())


def _apply_residual_scaling(
    pred_res: torch.Tensor,
    Y: torch.Tensor,
    H_lr: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    scale_min: float,
    scale_max: float,
) -> torch.Tensor:
    mode = str(mode).lower()
    if mode == "none":
        return pred_res
    if mode != "pilot_ls":
        raise ValueError(f"Invalid residual_scale_mode: {mode}")

    if pred_res.dim() == 3:
        alpha = _pilot_ls_scale_single(pred_res, Y, H_lr, mask, scale_min, scale_max)
        return pred_res * pred_res.new_tensor(alpha)
    if pred_res.dim() == 4:
        scaled = []
        for b in range(pred_res.shape[0]):
            alpha = _pilot_ls_scale_single(
                pred_res[b], Y[b], H_lr[b], mask[b], scale_min, scale_max
            )
            scaled.append(pred_res[b] * pred_res.new_tensor(alpha))
        return torch.stack(scaled, dim=0)
    raise ValueError(f"Unexpected residual tensor shape: {tuple(pred_res.shape)}")


def nmse_torch(H_est: torch.Tensor, H_true: torch.Tensor) -> float:
    num = torch.linalg.norm((H_est - H_true).reshape(-1)) ** 2
    den = torch.linalg.norm(H_true.reshape(-1)) ** 2 + 1e-12
    return float((num / den).real.item())


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    cfg: HybridTrainingConfig,
) -> Dict[str, float]:
    device = cfg.device or get_mps_device()
    model.train()
    total_loss = 0.0
    total_main = 0.0
    total_pilot = 0.0
    n_batches = 0

    for H_in, Y_in, mask_in in loader:
        # Low-rank on CPU (complex safe), NN on device
        H_cpu = _ensure_torch(H_in, torch.device("cpu"), force_complex=True)
        Y_cpu = _ensure_torch(Y_in, torch.device("cpu"), force_complex=True)
        mask_cpu = _ensure_torch(mask_in, torch.device("cpu")).bool()

        with torch.no_grad():
            H_lr_cpu = _low_rank_batch(Y_cpu, mask_cpu, cfg)
            residual_cpu = H_cpu - H_lr_cpu
            target = complex_to_channels(residual_cpu).float()

        inp = build_input_channels(
            Y_cpu,
            mask_cpu,
            include_mask=cfg.include_mask,
            H_lr=H_lr_cpu,
            include_low_rank=cfg.include_low_rank_input,
        ).float()

        inp = inp.to(device)
        target = target.to(device)

        if inp.dim() == 4:
            inp = inp.unsqueeze(0)
            target = target.unsqueeze(0)

        pred = model(inp)
        pred_use = pred
        if pred_use.shape[1] != target.shape[1]:
            pred_use = pred_use[:, : target.shape[1]]
        loss_main = nn.functional.mse_loss(pred_use, target)
        loss_pilot = torch.tensor(0.0, device=device)
        if cfg.pilot_loss_weight > 0.0:
            H_lr_ch = complex_to_channels(H_lr_cpu).float().to(device)
            Y_ch = complex_to_channels(Y_cpu).float().to(device)
            if H_lr_ch.dim() == 4:
                H_lr_ch = H_lr_ch.unsqueeze(0)
            if Y_ch.dim() == 4:
                Y_ch = Y_ch.unsqueeze(0)

            mask_f = mask_cpu.to(device=device, dtype=pred.dtype)
            if mask_f.dim() == 3:
                mask_f = mask_f.unsqueeze(0)
            mask_f = mask_f.unsqueeze(1)

            H_hat_ch = H_lr_ch + pred_use
            diff = (H_hat_ch - Y_ch) * mask_f
            denom = mask_f.sum() * H_hat_ch.shape[1] + 1e-8
            loss_pilot = diff.pow(2).sum() / denom

        loss = loss_main + cfg.pilot_loss_weight * loss_pilot

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        total_loss += loss.item()
        total_main += loss_main.item()
        total_pilot += float(loss_pilot.item())
        n_batches += 1

        optimizer.step()

    denom = max(1, n_batches)
    return {
        "loss": total_loss / denom,
        "loss_main": total_main / denom,
        "loss_pilot": total_pilot / denom,
    }


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    cfg: HybridTrainingConfig,
) -> Dict[str, float]:
    device = cfg.device or get_mps_device()
    model.eval()
    nmse_vals: List[float] = []

    with torch.no_grad():
        for H_in, Y_in, mask_in in loader:
            H_cpu = _ensure_torch(H_in, torch.device("cpu"), force_complex=True)
            Y_cpu = _ensure_torch(Y_in, torch.device("cpu"), force_complex=True)
            mask_cpu = _ensure_torch(mask_in, torch.device("cpu")).bool()

            H_lr_cpu = _low_rank_batch(Y_cpu, mask_cpu, cfg)
            inp = build_input_channels(
                Y_cpu,
                mask_cpu,
                include_mask=cfg.include_mask,
                H_lr=H_lr_cpu,
                include_low_rank=cfg.include_low_rank_input,
            ).float()
            inp = inp.to(device)
            if inp.dim() == 4:
                inp = inp.unsqueeze(0)
            pred_res = model(inp)
            if pred_res.shape[1] > 2:
                pred_res = pred_res[:, :2]
            pred_res_c = channels_to_complex(pred_res).detach().cpu()
            pred_res_c = _apply_residual_scaling(
                pred_res_c,
                Y_cpu,
                H_lr_cpu,
                mask_cpu,
                mode=getattr(cfg, "residual_scale_mode", "none"),
                scale_min=float(getattr(cfg, "residual_scale_min", 0.0)),
                scale_max=float(getattr(cfg, "residual_scale_max", 2.0)),
            )
            H_hat_cpu = H_lr_cpu + pred_res_c

            if H_hat_cpu.dim() == 3:
                nmse_vals.append(nmse_torch(H_hat_cpu, H_cpu))
            else:
                for b in range(H_hat_cpu.shape[0]):
                    nmse_vals.append(nmse_torch(H_hat_cpu[b], H_cpu[b]))

    return {"nmse": float(np.mean(nmse_vals)) if nmse_vals else 0.0}


def train_hybrid_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: HybridTrainingConfig,
) -> Dict[str, List[float]]:
    device = cfg.device or get_mps_device()
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)

    history = {"loss": [], "val_nmse": []}
    if cfg.pilot_loss_weight > 0.0:
        history["loss_main"] = []
        history["loss_pilot"] = []

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    patience = max(0, int(getattr(cfg, "early_stop_patience", 0)))
    min_delta = float(getattr(cfg, "early_stop_min_delta", 0.0))
    patience_count = 0

    for epoch in range(cfg.epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, cfg)
        loss = train_metrics["loss"]
        history["loss"].append(loss)
        if cfg.pilot_loss_weight > 0.0:
            history["loss_main"].append(train_metrics["loss_main"])
            history["loss_pilot"].append(train_metrics["loss_pilot"])

        if val_loader is not None:
            metrics = eval_epoch(model, val_loader, cfg)
            history["val_nmse"].append(metrics["nmse"])
            if cfg.pilot_loss_weight > 0.0:
                print(
                    f"Epoch {epoch+1}/{cfg.epochs} | loss={loss:.4e} | "
                    f"pilot={train_metrics['loss_pilot']:.4e} | val_nmse={metrics['nmse']:.4e}"
                )
            else:
                print(f"Epoch {epoch+1}/{cfg.epochs} | loss={loss:.4e} | val_nmse={metrics['nmse']:.4e}")

            if patience > 0:
                if metrics["nmse"] < (best_val - min_delta):
                    best_val = metrics["nmse"]
                    best_epoch = epoch + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= patience:
                        print(
                            f"Early stopping at epoch {epoch+1} "
                            f"(best epoch {best_epoch}, val_nmse={best_val:.4e})"
                        )
                        break
        else:
            if cfg.pilot_loss_weight > 0.0:
                print(
                    f"Epoch {epoch+1}/{cfg.epochs} | loss={loss:.4e} | "
                    f"pilot={train_metrics['loss_pilot']:.4e}"
                )
            else:
                print(f"Epoch {epoch+1}/{cfg.epochs} | loss={loss:.4e}")

    if best_state is not None:
        model.load_state_dict(best_state)
        history["best_epoch"] = best_epoch
        history["best_val_nmse"] = best_val

    return history


def save_hybrid_checkpoint(
    path: str,
    model: nn.Module,
    in_channels: int,
    base_channels: int,
    train_cfg: HybridTrainingConfig,
    estimator_cfg: HybridEstimatorConfig,
    history: Optional[Dict[str, List[float]]] = None,
) -> None:
    ckpt = {
        "model_state": model.state_dict(),
        "model_arch": "Residual3DUNet",
        "model_in_channels": in_channels,
        "model_base_channels": base_channels,
        "train_cfg": train_cfg.__dict__,
        "estimator_cfg": estimator_cfg.__dict__,
        "history": history or {},
    }
    torch.save(ckpt, path)


def load_hybrid_checkpoint(path: str, device: Optional[torch.device] = None) -> Dict:
    map_loc = device if device is not None else torch.device("cpu")
    return torch.load(path, map_location=map_loc)


def load_hybrid_model(
    path: str,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, HybridEstimatorConfig]:
    ckpt = load_hybrid_checkpoint(path, device=device)
    in_ch = int(ckpt.get("model_in_channels", 2))
    base_ch = int(ckpt.get("model_base_channels", 16))
    model = build_residual_unet(in_channels=in_ch, base_channels=base_ch)
    model.load_state_dict(ckpt["model_state"])
    est_cfg_dict = ckpt.get("estimator_cfg", {})
    est_cfg = HybridEstimatorConfig(**est_cfg_dict) if est_cfg_dict else HybridEstimatorConfig()
    if device is not None:
        model.to(device)
    return model, est_cfg


# =============================================================================
# Inference / estimator
# =============================================================================

@dataclass
class HybridEstimatorConfig:
    low_rank_method: str = "tucker"
    tucker_ranks: Tuple[int, int, int] = (4, 4, 4)
    cp_rank: int = 5
    tucker_iters: int = 20
    cp_iters: int = 30
    cp_als_iters: int = 10
    cp_method: str = "projection"
    rv_stage1_iters: int = 120
    rv_stage2_iters: int = 80
    rv_lr_stage1: float = 1e-3
    rv_lr_stage2: float = 1e-4
    rv_lambda_reg: float = 1e-4
    rv_tol: float = 1e-6
    rv_line_search: bool = True
    base_seed: int = 42
    include_mask: bool = False
    include_low_rank_input: bool = False
    residual_scale_mode: str = "none"  # 'none' | 'pilot_ls'
    residual_scale_min: float = 0.0
    residual_scale_max: float = 2.0
    use_tensorly: bool = False
    device: Optional[torch.device] = None


class HybridTNNEstimator:
    """Hybrid estimator: low-rank + NN residual (PyTorch)."""

    def __init__(self, model: nn.Module, cfg: HybridEstimatorConfig):
        self.model = model
        self.cfg = cfg
        model_in_ch = _get_model_in_channels(self.model)
        if model_in_ch is not None:
            expected_in_ch = _expected_input_channels(
                include_mask=bool(getattr(self.cfg, "include_mask", False)),
                include_low_rank=bool(getattr(self.cfg, "include_low_rank_input", False)),
            )
            if expected_in_ch != model_in_ch:
                inferred = _infer_input_flags_from_channels(model_in_ch)
                if inferred is not None:
                    self.cfg.include_mask, self.cfg.include_low_rank_input = inferred
                    warnings.warn(
                        "Adjusted HybridEstimatorConfig input flags to match checkpoint "
                        f"in_channels={model_in_ch} (include_mask={inferred[0]}, "
                        f"include_low_rank_input={inferred[1]})."
                    )
                else:
                    warnings.warn(
                        f"Could not infer input flags for checkpoint in_channels={model_in_ch}. "
                        "Inference may fail if config is incompatible."
                    )
        force_cpu = str(os.environ.get("MIMO_TN_FORCE_CPU", "0")).strip().lower() in {
            "1", "true", "yes", "on"
        }
        self.device = torch.device("cpu") if force_cpu else (cfg.device or get_mps_device())
        try:
            self.model.to(self.device)
        except Exception as exc:
            warnings.warn(f"Failed to move model to {self.device} ({exc}); falling back to CPU.")
            self.device = torch.device("cpu")
            self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def estimate(self, Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        Y_cpu = _ensure_torch(Y, torch.device("cpu"), force_complex=True)
        mask_cpu = _ensure_torch(mask, torch.device("cpu")).bool()

        H_lr_cpu = _low_rank_batch(Y_cpu, mask_cpu, self.cfg)

        inp = build_input_channels(
            Y_cpu,
            mask_cpu,
            include_mask=self.cfg.include_mask,
            H_lr=H_lr_cpu,
            include_low_rank=self.cfg.include_low_rank_input,
        ).float().unsqueeze(0)
        inp = inp.to(self.device)
        pred_res = self.model(inp)
        if pred_res.shape[1] > 2:
            pred_res = pred_res[:, :2]
        pred_res_c = channels_to_complex(pred_res)[0].detach().cpu()
        pred_res_c = _apply_residual_scaling(
            pred_res_c,
            Y_cpu,
            H_lr_cpu,
            mask_cpu,
            mode=getattr(self.cfg, "residual_scale_mode", "none"),
            scale_min=float(getattr(self.cfg, "residual_scale_min", 0.0)),
            scale_max=float(getattr(self.cfg, "residual_scale_max", 2.0)),
        )
        H_hat = H_lr_cpu + pred_res_c

        return to_numpy(H_hat)


# =============================================================================
# Minimal usage example (optional)
# =============================================================================

if __name__ == "__main__":
    # Quick smoke test on synthetic data
    device = get_mps_device()
    cfg = HybridTrainingConfig(epochs=2, batch_size=1, device=device)

    chan_cfg = ChannelConfig(Nr=16, Nt=16, Nf=32, L=5)
    train_ds = SyntheticChannelDataset(8, chan_cfg, pilot_ratio=0.08, snr_db=10.0)
    val_ds = SyntheticChannelDataset(2, chan_cfg, pilot_ratio=0.08, snr_db=10.0, base_seed=1000)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    in_ch = 2 + (2 if cfg.include_low_rank_input else 0) + (1 if cfg.include_mask else 0)
    model = build_residual_unet(in_channels=in_ch, base_channels=8)

    train_hybrid_model(model, train_loader, val_loader, cfg)
