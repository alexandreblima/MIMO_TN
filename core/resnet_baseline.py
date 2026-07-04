#!/usr/bin/env python3
"""
core/resnet_baseline.py
ResNet baseline for MIMO channel estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .hybrid_tn_nn import (
    complex_to_channels,
    channels_to_complex,
    build_input_channels,
    get_mps_device,
    _ensure_torch,
)


# =============================================================================
# Model
# =============================================================================

class ResBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + x)


class ResNet3D(nn.Module):
    def __init__(self, in_channels: int = 2, base_channels: int = 32, num_blocks: int = 4):
        super().__init__()
        self.in_conv = nn.Conv3d(in_channels, base_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.blocks = nn.Sequential(*[ResBlock3D(base_channels) for _ in range(num_blocks)])
        self.out_conv = nn.Conv3d(base_channels, 2, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.in_conv(x))
        x = self.blocks(x)
        x = self.out_conv(x)
        return x


def build_resnet3d(in_channels: int, base_channels: int, num_blocks: int) -> ResNet3D:
    return ResNet3D(in_channels=in_channels, base_channels=base_channels, num_blocks=num_blocks)


# =============================================================================
# Training config
# =============================================================================

@dataclass
class ResNetTrainingConfig:
    lr: float = 1e-3
    epochs: int = 10
    batch_size: int = 2
    include_mask: bool = False
    pilot_loss_weight: float = 0.0
    early_stop_patience: int = 0
    early_stop_min_delta: float = 0.0
    device: Optional[torch.device] = None


@dataclass
class ResNetEstimatorConfig:
    include_mask: bool = False
    device: Optional[torch.device] = None
    base_channels: int = 32
    num_blocks: int = 4


# =============================================================================
# Training / evaluation
# =============================================================================


def _pilot_consistency_loss(
    pred_ch: torch.Tensor,
    Y_ch: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask.unsqueeze(0)
    mask = mask.unsqueeze(1)
    diff = (pred_ch - Y_ch) * mask
    denom = mask.sum() * pred_ch.shape[1] + 1e-8
    return diff.pow(2).sum() / denom


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    cfg: ResNetTrainingConfig,
) -> Dict[str, float]:
    device = cfg.device or get_mps_device()
    model.train()
    total_loss = 0.0
    total_main = 0.0
    total_pilot = 0.0
    n_batches = 0

    for H_in, Y_in, mask_in in loader:
        H_cpu = _ensure_torch(H_in, torch.device("cpu"), force_complex=True)
        Y_cpu = _ensure_torch(Y_in, torch.device("cpu"), force_complex=True)
        mask_cpu = _ensure_torch(mask_in, torch.device("cpu")).bool()

        target = complex_to_channels(H_cpu).float()
        inp = build_input_channels(Y_cpu, mask_cpu, include_mask=cfg.include_mask).float()

        inp = inp.to(device)
        target = target.to(device)

        if inp.dim() == 4:
            inp = inp.unsqueeze(0)
            target = target.unsqueeze(0)

        pred = model(inp)
        loss_main = nn.functional.mse_loss(pred, target)
        loss_pilot = torch.tensor(0.0, device=device)
        if cfg.pilot_loss_weight > 0.0:
            Y_ch = complex_to_channels(Y_cpu).float().to(device)
            if Y_ch.dim() == 4:
                Y_ch = Y_ch.unsqueeze(0)
            loss_pilot = _pilot_consistency_loss(pred, Y_ch, mask_cpu.to(device))

        loss = loss_main + cfg.pilot_loss_weight * loss_pilot

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_main += loss_main.item()
        total_pilot += float(loss_pilot.item())
        n_batches += 1

    denom = max(1, n_batches)
    return {
        "loss": total_loss / denom,
        "loss_main": total_main / denom,
        "loss_pilot": total_pilot / denom,
    }


def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    cfg: ResNetTrainingConfig,
) -> Dict[str, float]:
    device = cfg.device or get_mps_device()
    model.eval()
    nmse_vals: List[float] = []

    with torch.no_grad():
        for H_in, Y_in, mask_in in loader:
            H_cpu = _ensure_torch(H_in, torch.device("cpu"), force_complex=True)
            Y_cpu = _ensure_torch(Y_in, torch.device("cpu"), force_complex=True)
            mask_cpu = _ensure_torch(mask_in, torch.device("cpu")).bool()

            inp = build_input_channels(Y_cpu, mask_cpu, include_mask=cfg.include_mask).float().to(device)
            if inp.dim() == 4:
                inp = inp.unsqueeze(0)
            pred = model(inp)
            pred_c = channels_to_complex(pred).detach().cpu()

            if pred_c.dim() == 3:
                num = torch.linalg.norm((pred_c - H_cpu).reshape(-1)) ** 2
                den = torch.linalg.norm(H_cpu.reshape(-1)) ** 2 + 1e-12
                nmse_vals.append(float((num / den).real.item()))
            else:
                for b in range(pred_c.shape[0]):
                    num = torch.linalg.norm((pred_c[b] - H_cpu[b]).reshape(-1)) ** 2
                    den = torch.linalg.norm(H_cpu[b].reshape(-1)) ** 2 + 1e-12
                    nmse_vals.append(float((num / den).real.item()))

    return {"nmse": float(np.mean(nmse_vals)) if nmse_vals else 0.0}


def train_resnet_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: ResNetTrainingConfig,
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
    patience = max(0, int(cfg.early_stop_patience))
    min_delta = float(cfg.early_stop_min_delta)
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
                        print(f"Early stopping at epoch {epoch+1} (best epoch {best_epoch}, val_nmse={best_val:.4e})")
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


# =============================================================================
# Checkpoint IO
# =============================================================================


def save_resnet_checkpoint(
    path: str,
    model: nn.Module,
    in_channels: int,
    base_channels: int,
    num_blocks: int,
    train_cfg: ResNetTrainingConfig,
    history: Optional[Dict[str, List[float]]] = None,
) -> None:
    ckpt = {
        "model_state": model.state_dict(),
        "model_arch": "ResNet3D",
        "model_in_channels": in_channels,
        "model_base_channels": base_channels,
        "model_num_blocks": num_blocks,
        "train_cfg": train_cfg.__dict__,
        "history": history or {},
    }
    torch.save(ckpt, path)


def load_resnet_checkpoint(path: str, device: Optional[torch.device] = None) -> Dict:
    map_loc = device if device is not None else torch.device("cpu")
    return torch.load(path, map_location=map_loc)


def load_resnet_model(
    path: str,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, ResNetEstimatorConfig]:
    ckpt = load_resnet_checkpoint(path, device=device)
    in_ch = int(ckpt.get("model_in_channels", 2))
    base_ch = int(ckpt.get("model_base_channels", 32))
    num_blocks = int(ckpt.get("model_num_blocks", 4))
    model = build_resnet3d(in_channels=in_ch, base_channels=base_ch, num_blocks=num_blocks)
    model.load_state_dict(ckpt["model_state"])
    est_cfg = ResNetEstimatorConfig(
        include_mask=in_ch > 2,
        base_channels=base_ch,
        num_blocks=num_blocks,
        device=device,
    )
    if device is not None:
        model.to(device)
    return model, est_cfg


# =============================================================================
# Estimator wrapper
# =============================================================================

class ResNetNN:
    """Inference wrapper for ResNet baseline."""

    def __init__(self, model: nn.Module, cfg: ResNetEstimatorConfig):
        self.model = model
        self.cfg = cfg
        self.device = cfg.device or get_mps_device()
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def estimate(self, Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        Y_cpu = _ensure_torch(Y, torch.device("cpu"), force_complex=True)
        mask_cpu = _ensure_torch(mask, torch.device("cpu")).bool()
        inp = build_input_channels(Y_cpu, mask_cpu, include_mask=self.cfg.include_mask).float().unsqueeze(0)
        inp = inp.to(self.device)
        pred = self.model(inp)
        pred_c = channels_to_complex(pred)[0].detach().cpu()
        return pred_c.numpy()


if __name__ == "__main__":
    # Minimal smoke test
    device = get_mps_device()
    model = build_resnet3d(in_channels=2, base_channels=8, num_blocks=2)
    dummy = torch.zeros((1, 2, 8, 8, 16)).to(device)
    model.to(device)
    out = model(dummy)
    print(out.shape)
