#!/usr/bin/env python3
"""
experiments/plotting.py
Funções de visualização para experimentos TN-MIMO.
Salva figuras em PNG + PDF + SVG (mesmo stem).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullLocator

# =========================================================
# Configuração global de estilo
# =========================================================
PAPER_STYLE = {
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "figure.figsize": (7.5, 4.5),
    "figure.dpi": 100,
    "savefig.dpi": 600,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "svg.fonttype": "none",
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
}
plt.rcParams.update(PAPER_STYLE)

# Cores e estilos para métodos
# Keep empty to show all baselines (including LMMSE) in paper figures.
HIDDEN_METHODS = set()

METHOD_STYLES = {
    "ls": {"color": "#111111", "marker": "o", "linestyle": "--", "label": "LS"},
    "tucker": {"color": "#000080", "marker": "s", "linestyle": "-", "label": "Tucker"},
    "riemannian_vandermonde": {
        "color": "#1f77b4",
        "marker": "D",
        "linestyle": "-.",
        "label": "Tucker (Riemannian)",
    },
    "cp": {"color": "#d627d6", "marker": "^", "linestyle": "-", "label": "CP"},
    "oracle": {"color": "#9467bd", "marker": "D", "linestyle": ":", "label": "Oracle"},
    "nn": {"color": "#d62728", "marker": "v", "linestyle": "-", "label": "NN"},
    "tensor_nn": {"color": "#d62728", "marker": "p", "linestyle": "-", "label": "Tensor-NN"},
    "omp": {"color": "#2ca02c", "marker": "X", "linestyle": "--", "label": "OMP"},
    "resnet": {"color": "#7f7f7f", "marker": "h", "linestyle": "-", "label": "ResNet"},
    "lmmse": {"color": "#B34700", "marker": "v", "linestyle": "-.", "label": "LMMSE"},
    "lmmse_oracle": {"color": "#00A6D6", "marker": "<", "linestyle": ":", "label": "LMMSE-Oracle"},
    "lmmse_kron": {"color": "#555555", "marker": ">", "linestyle": "-.", "label": "LMMSE-Kron"},
}


def _tensor_nn_variant_cfg(config: Optional[Dict], method: str) -> Dict:
    if not isinstance(config, dict):
        return {}
    variants = config.get("tensor_nn_variants", {})
    if not isinstance(variants, dict):
        return {}
    variant_cfg = variants.get(method, {})
    return dict(variant_cfg) if isinstance(variant_cfg, dict) else {}


def _config_method_styles(config: Optional[Dict]) -> Dict[str, Dict]:
    styles: Dict[str, Dict] = {}
    if not isinstance(config, dict):
        return styles

    raw_styles = config.get("method_styles", {})
    if isinstance(raw_styles, dict):
        for method, style_cfg in raw_styles.items():
            if isinstance(style_cfg, dict):
                styles[str(method)] = dict(style_cfg)

    # Backward-compatible support for labels/styles defined inline in tensor_nn_variants.
    variants = config.get("tensor_nn_variants", {})
    if isinstance(variants, dict):
        for method, variant_cfg in variants.items():
            if not isinstance(variant_cfg, dict):
                continue
            extra_style = {}
            if variant_cfg.get("label") is not None:
                extra_style["label"] = str(variant_cfg["label"])
            if isinstance(variant_cfg.get("style"), dict):
                extra_style.update(variant_cfg["style"])
            if extra_style:
                styles.setdefault(str(method), {}).update(extra_style)

    return styles


def _resolve_method_style(method: str, config: Optional[Dict] = None) -> Dict:
    style = dict(METHOD_STYLES.get(method, {}))
    variant_cfg = _tensor_nn_variant_cfg(config, method)

    if not style and method.startswith("tensor_nn"):
        style = dict(METHOD_STYLES.get("tensor_nn", {}))
        if method != "tensor_nn":
            style["color"] = "#ff7f0e"
            style["marker"] = "P"
            style["linestyle"] = "--"
            low_rank_method = str(variant_cfg.get("low_rank_method", "")).strip().upper()
            style["label"] = f"Tensor-NN({low_rank_method})" if low_rank_method else method

    if not style:
        style = {"color": "gray", "marker": "x", "linestyle": "-", "label": method}

    style.update(_config_method_styles(config).get(method, {}))
    style.setdefault("label", method)
    return style


def _minor_locator_for_scale(scale: str):
    if scale == "linear":
        return AutoMinorLocator()
    if scale == "log":
        return LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1)
    return NullLocator()


def _apply_axis_style(ax: plt.Axes, grid: bool = True) -> None:
    """Uniformize axes to paper-style (grids, minor ticks, inward ticks)."""
    if grid:
        ax.grid(True, which="major", alpha=0.35)
        ax.grid(True, which="minor", alpha=0.15, linestyle=":")
    ax.xaxis.set_minor_locator(_minor_locator_for_scale(ax.get_xscale()))
    ax.yaxis.set_minor_locator(_minor_locator_for_scale(ax.get_yscale()))
    ax.tick_params(direction="in", top=True, right=True, length=5, width=0.8)


def _apply_layout(fig: plt.Figure) -> None:
    """Avoid tight_layout warnings when constrained_layout is enabled."""
    if not fig.get_constrained_layout():
        fig.tight_layout()


# =========================================================
# Saving helpers
# =========================================================
def save_figure_multi(
    fig: plt.Figure,
    save_path: str,
    formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    dpi: int = 600,
    bbox_inches: str = "tight",
) -> None:
    """
    Salva a figura em múltiplos formatos usando o mesmo 'stem' de save_path.
    Ex.: save_path=".../exp1_nmse" -> exp1_nmse.png, exp1_nmse.pdf, exp1_nmse.svg
    Se save_path já vier com extensão, ela é removida e substituída pelo stem.
    """
    p = Path(save_path)
    stem = p.with_suffix("")  # remove extensão se houver

    _apply_layout(fig)

    for ext in formats:
        out = stem.with_suffix(f".{ext}")
        ext_l = ext.lower()

        # dpi é aplicado também em formatos vetoriais (afeta elementos rasterizados, se houver)
        fig.savefig(out, dpi=dpi, bbox_inches=bbox_inches)

        print(f"Figura salva: {out}")


# =========================================================
# Plots
# =========================================================
def plot_nmse_vs_sweep(
    sweep_values: np.ndarray,
    nmse_dict: Dict[str, np.ndarray],
    sweep_label: str,
    config: Optional[Dict] = None,
    title: str = None,
    log_scale: bool = True,
    y_label: str = "NMSE",
    std_dict: Optional[Dict[str, np.ndarray]] = None,
    save_path: Optional[str] = None,  # stem recomendado
    save_formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    show: bool = True,
) -> plt.Figure:
    """
    Plota NMSE vs variável de sweep para múltiplos métodos.

    Args:
        sweep_values: Valores do eixo x
        nmse_dict: {método: array de NMSE}
        sweep_label: Label do eixo x
        title: Título do gráfico
        log_scale: Se True, usa escala log no eixo y
        std_dict: {método: array de std} para barras de erro
        save_path: Caminho (stem) para salvar figura (sem extensão é recomendado)
        save_formats: ("png","pdf","svg") por padrão
        show: Se True, mostra figura

    Returns:
        Figure matplotlib
    """
    fig, ax = plt.subplots(constrained_layout=True)

    plot_nmse = {k: v for k, v in nmse_dict.items() if k not in HIDDEN_METHODS}
    plot_std = None
    if std_dict is not None:
        plot_std = {k: v for k, v in std_dict.items() if k not in HIDDEN_METHODS}

    for method, nmse_arr in plot_nmse.items():
        style = _resolve_method_style(method, config=config)

        if plot_std is not None and method in plot_std:
            ax.errorbar(
                sweep_values,
                nmse_arr,
                yerr=plot_std[method],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                label=style["label"],
                linewidth=1.8,
                markersize=6,
                capsize=3,
            )
        else:
            plot_func = ax.semilogy if log_scale else ax.plot
            plot_func(
                sweep_values,
                nmse_arr,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                label=style["label"],
                linewidth=1.8,
                markersize=6,
            )

    ax.set_xlabel(sweep_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, ncols=2)
    if log_scale:
        ax.set_yscale("log")
    _apply_axis_style(ax)
    _apply_layout(fig)

    if save_path:
        save_figure_multi(fig, save_path, formats=save_formats)

    if show:
        plt.show()

    return fig


def plot_comparison_matrix(
    results_list: List[Dict],
    metric: str = "nmse",
    save_path: Optional[str] = None,  # stem recomendado
    save_formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    show: bool = True,
) -> plt.Figure:
    """
    Plota matriz de comparação entre experimentos (subplots em 1 linha).

    Args:
        results_list: Lista de dicionários de resultados
        metric: Métrica a plotar (mantido para compatibilidade; assume nmse no JSON)
        save_path: Caminho (stem) para salvar
        save_formats: ("png","pdf","svg") por padrão
        show: Se True, mostra figura
    """
    n_exp = len(results_list)
    fig, axes = plt.subplots(
        1, n_exp, figsize=(4 * n_exp, 4), sharey=True, constrained_layout=True
    )
    if n_exp == 1:
        axes = [axes]

    for idx, (ax, results) in enumerate(zip(axes, results_list)):
        config = results.get("config", {})
        sweep_values = results.get("sweep_values", [])

        for method, metrics in results.get("results", {}).items():
            if method in HIDDEN_METHODS:
                continue
            nmse_means = [metrics[f"sweep_{i}"]["mean"] for i in range(len(sweep_values))]
            style = _resolve_method_style(method, config=config)
            ax.semilogy(
                sweep_values,
                nmse_means,
                color=style["color"],
                marker=style["marker"],
                linestyle=style.get("linestyle", "-"),
                label=style.get("label", method),
                linewidth=1.5,
            )

        ax.set_xlabel(config.get("sweep_var", "x"))
        if idx == 0:
            ax.set_ylabel("NMSE")
        ax.legend(fontsize=8, frameon=False)
        _apply_axis_style(ax)

    _apply_layout(fig)

    if save_path:
        save_figure_multi(fig, save_path, formats=save_formats)

    if show:
        plt.show()

    return fig


def plot_channel_tensor(
    H: np.ndarray,
    freq_idx: int = 0,
    title: Optional[str] = None,
    save_path: Optional[str] = None,  # stem recomendado
    save_formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    show: bool = True,
) -> plt.Figure:
    """
    Visualiza uma slice de frequência do tensor de canal.

    Args:
        H: Tensor de canal (Nr, Nt, Nf)
        freq_idx: Índice da subportadora
        title: Título
        save_path: Caminho (stem) para salvar
        save_formats: ("png","pdf","svg")
        show: Se True, mostra
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    H_slice = H[:, :, freq_idx]

    # Magnitude
    im0 = axes[0].imshow(np.abs(H_slice), aspect="auto", cmap="viridis")
    if title:
        axes[0].set_title(f"{title} - Magnitude (f={freq_idx})")
    axes[0].set_xlabel("TX antenna")
    axes[0].set_ylabel("RX antenna")
    plt.colorbar(im0, ax=axes[0])

    # Fase
    im1 = axes[1].imshow(np.angle(H_slice), aspect="auto", cmap="twilight")
    if title:
        axes[1].set_title(f"{title} - Phase (f={freq_idx})")
    axes[1].set_xlabel("TX antenna")
    axes[1].set_ylabel("RX antenna")
    plt.colorbar(im1, ax=axes[1])

    for ax in axes:
        _apply_axis_style(ax, grid=False)
    _apply_layout(fig)

    if save_path:
        save_figure_multi(fig, save_path, formats=save_formats)

    if show:
        plt.show()

    return fig


def plot_singular_values(
    H: np.ndarray,
    title: Optional[str] = None,
    save_path: Optional[str] = None,  # stem recomendado
    save_formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    show: bool = True,
) -> plt.Figure:
    """
    Plota valores singulares dos unfoldings do tensor.
    Mostra a estrutura de baixo rank em cada modo.
    """
    from core.tensor_ops import unfold

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    mode_names = ["RX (mode-0)", "TX (mode-1)", "Freq (mode-2)"]

    for mode, (ax, name) in enumerate(zip(axes, mode_names)):
        X_mat = unfold(H, mode)
        _, S, _ = np.linalg.svd(X_mat, full_matrices=False)

        # Normalizar
        S_norm = S / (S[0] + 1e-12)

        ax.semilogy(S_norm, "o-", linewidth=1.5, markersize=4)
        ax.axhline(y=0.01, linestyle="--", alpha=0.5, label="1% threshold")
        ax.set_xlabel("Singular value index")
        ax.set_ylabel("Normalized singular value")
        if title:
            ax.set_title(f"{name}\nRank ≈ {np.sum(S_norm > 0.01)}")
        ax.legend(frameon=False)
        _apply_axis_style(ax)

    if title:
        fig.suptitle(title, fontsize=14)
    _apply_layout(fig)

    if save_path:
        save_figure_multi(fig, save_path, formats=save_formats)

    if show:
        plt.show()

    return fig


def plot_convergence(
    iterations: np.ndarray,
    nmse_per_iter: np.ndarray,
    title: Optional[str] = None,
    save_path: Optional[str] = None,  # stem recomendado
    save_formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    show: bool = True,
) -> plt.Figure:
    """
    Plota convergência de algoritmo iterativo.
    """
    fig, ax = plt.subplots(constrained_layout=True)

    ax.semilogy(iterations, nmse_per_iter, "o-", linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("NMSE")
    if title:
        ax.set_title(title)
    _apply_axis_style(ax)
    _apply_layout(fig)

    if save_path:
        save_figure_multi(fig, save_path, formats=save_formats)

    if show:
        plt.show()

    return fig


# =========================================================
# IO: carregar JSON e gerar plot padrão
# =========================================================
def load_and_plot_results(
    result_path: str,
    save_dir: Optional[str] = None,
    save_formats: Tuple[str, ...] = ("png", "pdf", "svg"),
    show: bool = True,
    show_errorbars: bool = False,
    y_in_db: bool = False,
):
    """
    Carrega resultados JSON e gera plots padrão.

    Args:
        result_path: Caminho do arquivo JSON
        save_dir: Diretório para salvar figuras (opcional)
        save_formats: formatos a salvar (default: png,pdf,svg)
        show: Se True, mostra figura
    """
    with open(result_path, "r") as f:
        results = json.load(f)

    config = results["config"]
    sweep_values = np.array(results["sweep_values"], dtype=np.float32)

    # Extrair NMSE (linear ou em dB)
    nmse_dict: Dict[str, np.ndarray] = {}
    std_dict: Optional[Dict[str, np.ndarray]] = {} if show_errorbars else None

    for method, metrics in results["results"].items():
        nmse_means = np.array(
            [metrics[f"sweep_{i}"]["mean"] for i in range(len(sweep_values))],
            dtype=np.float64,
        )
        if y_in_db:
            nmse_means = 10.0 * np.log10(np.maximum(nmse_means, 1e-12))
        nmse_dict[method] = np.array(nmse_means, dtype=np.float64)
        if show_errorbars:
            nmse_stds = [metrics[f"sweep_{i}"]["std"] for i in range(len(sweep_values))]
            std_dict[method] = np.array(nmse_stds, dtype=np.float64)

    # Determinar label do sweep
    sweep_labels = {
        "pilot_ratio": r"$\rho$",
        "snr": "SNR (dB)",
        "L_paths": "Number of Paths L",
        "ranks": "Tucker Rank",
    }
    sweep_label = sweep_labels.get(config.get("sweep_var", ""), config.get("sweep_var", "x"))

    # Determinar save path (stem)
    save_path = None
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        # usa o "name" do experimento (ex.: exp1_pilots, exp2_snr, ...)
        suffix = "_nmse_db" if y_in_db else "_nmse"
        save_path = str(Path(save_dir) / f"{config.get('name','experiment')}{suffix}")

    return plot_nmse_vs_sweep(
        sweep_values=sweep_values,
        nmse_dict=nmse_dict,
        sweep_label=sweep_label,
        config=config,
        title=None,
        log_scale=not y_in_db,
        y_label="NMSE (dB)" if y_in_db else "NMSE",
        std_dict=std_dict if show_errorbars else None,
        save_path=save_path,
        save_formats=save_formats,
        show=show,
    )
