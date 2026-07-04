#!/usr/bin/env python3
"""
sample_complexity_analysis.py
Post-process grid experiments (L x pilot_ratio) to produce:
  - NMSE curves with confidence bands (per L)
  - Phase-transition heatmap
  - Empirical thresholds |Omega|_min and oversampling factor
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from experiments.plotting import PAPER_STYLE, save_figure_multi

plt.rcParams.update(PAPER_STYLE)


def _load_grid(path: Path) -> Dict:
    with path.open("r") as f:
        return json.load(f)


def _extract_matrices(grid: Dict, method: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) matrices for a given method."""
    runs = grid.get("runs", [])
    if not runs:
        return np.zeros((0, 0)), np.zeros((0, 0))

    grid_values = grid.get("grid_values", [])
    sweep_values = grid.get("sweep_values", [])

    nL = len(grid_values)
    nS = len(sweep_values)
    mean = np.zeros((nL, nS), dtype=float)
    std = np.zeros((nL, nS), dtype=float)

    for i, run in enumerate(runs):
        metrics = run.get("results", {}).get(method, {})
        for j in range(nS):
            m = metrics.get(f"sweep_{j}", {})
            mean[i, j] = float(m.get("mean", np.nan))
            std[i, j] = float(m.get("std", np.nan))

    return mean, std


def _normal_z(ci: float) -> float:
    # Simple mapping for common confidence levels without scipy
    if ci >= 0.99:
        return 2.576
    if ci >= 0.95:
        return 1.960
    if ci >= 0.90:
        return 1.645
    return 1.000


def plot_curves(
    sweep_values: List[float],
    grid_values: List[int],
    mean: np.ndarray,
    std: np.ndarray,
    mc_runs: int,
    snr_db: float,
    out_dir: Path,
    band: str = "ci",
    ci: float = 0.95,
) -> None:
    fig, ax = plt.subplots(constrained_layout=True)

    x = np.array(sweep_values, dtype=float)
    for idx, L in enumerate(grid_values):
        y = mean[idx, :]
        s = std[idx, :]
        if band == "ci":
            z = _normal_z(ci)
            delta = z * s / max(1, int(mc_runs))**0.5
        else:
            delta = s
        ax.semilogy(x, y, marker="o", linewidth=1.5, label=f"L={L}")
        if np.all(np.isfinite(delta)):
            lower = np.maximum(y - delta, 1e-12)
            upper = np.maximum(y + delta, 1e-12)
            ax.fill_between(x, lower, upper, alpha=0.15)

    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("NMSE")
    # no title (paper style)
    ax.legend(ncols=2, frameon=False)

    save_figure_multi(fig, str(out_dir / f"sample_complexity_snr{int(snr_db)}_curves"))
    plt.close(fig)


def plot_heatmap(
    sweep_values: List[float],
    grid_values: List[int],
    mean: np.ndarray,
    snr_db: float,
    out_dir: Path,
) -> None:
    fig, ax = plt.subplots(constrained_layout=True)
    safe = np.maximum(mean, 1e-12)
    im = ax.imshow(safe, aspect="auto", origin="lower", norm=LogNorm())
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("Number of Paths L")
    ax.set_xticks(range(len(sweep_values)))
    ax.set_xticklabels([str(v) for v in sweep_values])
    ax.set_yticks(range(len(grid_values)))
    ax.set_yticklabels([str(v) for v in grid_values])
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("NMSE")
    # no title (paper style)

    save_figure_multi(fig, str(out_dir / f"sample_complexity_snr{int(snr_db)}_heatmap"))
    plt.close(fig)


def compute_threshold_table(
    sweep_values: List[float],
    grid_values: List[int],
    mean: np.ndarray,
    success_threshold: float,
    Nr: int,
    Nt: int,
    Nf: int,
    snr_db: float,
) -> List[Dict[str, float]]:
    out = []
    total_dim = Nr + Nt + Nf
    total_entries = Nr * Nt * Nf

    for idx, L in enumerate(grid_values):
        y = mean[idx, :]
        ratio_min = np.nan
        for r, val in zip(sweep_values, y):
            if np.isfinite(val) and val <= success_threshold:
                ratio_min = float(r)
                break

        if np.isnan(ratio_min):
            omega_min = np.nan
            c_emp = np.nan
        else:
            omega_min = ratio_min * total_entries
            c_emp = omega_min / (L * total_dim)

        out.append({
            "snr_db": float(snr_db),
            "L": int(L),
            "pilot_ratio_min": ratio_min,
            "omega_min": omega_min,
            "oversampling_factor": c_emp,
        })

    return out


def save_threshold_table(rows: List[Dict[str, float]], out_path: Path) -> None:
    import csv
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["snr_db", "L", "pilot_ratio_min", "omega_min", "oversampling_factor"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_bound(
    rows: List[Dict[str, float]],
    Nr: int,
    Nt: int,
    Nf: int,
    snr_db: float,
    C: float,
    out_dir: Path,
) -> None:
    total_dim = Nr + Nt + Nf
    L_all = np.array([r["L"] for r in rows], dtype=float)
    if L_all.size == 0:
        return
    bound = C * L_all * total_dim

    # Filter valid rows
    valid = [r for r in rows if np.isfinite(r["omega_min"])]
    L_vals = np.array([r["L"] for r in valid], dtype=float)
    omega_vals = np.array([r["omega_min"] for r in valid], dtype=float)

    fig, ax = plt.subplots(constrained_layout=True)
    if L_vals.size > 0:
        ax.plot(
            L_vals,
            omega_vals,
            "o-",
            color="#1f77b4",
            label="Empirical |Ω|min",
        )
    ax.plot(
        L_all,
        bound,
        "--",
        color="#D62728",
        label=f"C·L·(Nr+Nt+Nf), C={C:g}",
    )
    ax.set_xlabel("Number of Paths L")
    ax.set_ylabel("|Ω|min")
    # no title (paper style)
    ax.legend(frameon=False)

    save_figure_multi(fig, str(out_dir / f"sample_complexity_snr{int(snr_db)}_bound"))
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-process sample complexity grid results.")
    parser.add_argument(
        "--grid-json",
        type=str,
        nargs="+",
        required=True,
        help="Grid JSON files from run_grid_experiments.py",
    )
    parser.add_argument("--method", type=str, default="tucker")
    parser.add_argument("--success-threshold", type=float, default=1e-2)
    parser.add_argument("--band", type=str, default="ci", choices=["ci", "std"])
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--C", type=float, default=5.0)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, float]] = []

    for grid_path in args.grid_json:
        grid = _load_grid(Path(grid_path))
        grid_values = grid.get("grid_values", [])
        sweep_values = grid.get("sweep_values", [])
        runs = grid.get("runs", [])
        if not runs:
            continue

        # Infer metadata from first run
        cfg0 = runs[0].get("config", {})
        snr_db = float(cfg0.get("snr_db", 0.0))
        Nr = int(cfg0.get("Nr", 32))
        Nt = int(cfg0.get("Nt", 32))
        Nf = int(cfg0.get("Nf", 128))
        mc_runs = int(cfg0.get("mc_runs", 1))

        mean, std = _extract_matrices(grid, args.method)

        plot_curves(
            sweep_values=sweep_values,
            grid_values=grid_values,
            mean=mean,
            std=std,
            mc_runs=mc_runs,
            snr_db=snr_db,
            out_dir=out_dir,
            band=args.band,
            ci=args.ci,
        )
        plot_heatmap(
            sweep_values=sweep_values,
            grid_values=grid_values,
            mean=mean,
            snr_db=snr_db,
            out_dir=out_dir,
        )

        rows = compute_threshold_table(
            sweep_values=sweep_values,
            grid_values=grid_values,
            mean=mean,
            success_threshold=args.success_threshold,
            Nr=Nr,
            Nt=Nt,
            Nf=Nf,
            snr_db=snr_db,
        )
        all_rows.extend(rows)

        # Plot bound comparison per SNR
        plot_bound(
            rows=rows,
            Nr=Nr,
            Nt=Nt,
            Nf=Nf,
            snr_db=snr_db,
            C=args.C,
            out_dir=out_dir,
        )

    # Save combined table
    if all_rows:
        save_threshold_table(all_rows, out_dir / "sample_complexity_thresholds.csv")
        with (out_dir / "sample_complexity_thresholds.json").open("w") as f:
            json.dump(all_rows, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
