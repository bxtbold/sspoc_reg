"""Lean visualization utilities for benchmark accuracy and corruption robustness curves."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_STYLES: dict[str, dict[str, str]] = {
    "full": {"label": "Full Pixels (784)", "color": "#2ca02c", "marker": "P"},
    "random": {"label": "Random", "color": "#ff7f0e", "marker": "s"},
    "sspoc": {"label": "SSPOC", "color": "#1f77b4", "marker": "o"},
    "sspoc_l1": {"label": "SSPOC + L1", "color": "#17becf", "marker": "P"},
    "spatial_min_dist": {"label": "Spatial Min-Dist", "color": "#d62728", "marker": "^"},
    "corr_pairwise": {"label": "Corr-Pairwise", "color": "#008080", "marker": "D"},
}


def _style(method: str) -> dict[str, str | None]:
    return METHOD_STYLES.get(method, {"label": method, "color": None, "marker": "o"})


def _style_ax(
    ax: plt.Axes, *, xlabel: str = "", ylabel: str = "", title: str = "", grid_axis: str = "y"
) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5)
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _filter_methods(df: pd.DataFrame, methods: Sequence[str] | None = None) -> pd.DataFrame:
    if df.empty or "method" not in df.columns or methods is None:
        return df.copy()
    return df[df["method"].astype(str).isin(list(methods))].copy()


def _finish_fig(
    fig: plt.Figure, save_path: str | Path, title: str, *, legend_ax: plt.Axes | None = None,
    ncol: int = 4, dpi: int = 180,
) -> Path:
    if legend_ax is not None:
        h, lbl = legend_ax.get_legend_handles_labels()
        fig.legend(h, lbl, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(ncol, max(len(lbl), 1)), fontsize=9.2, frameon=False)
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_accuracy_vs_budget(agg_df: pd.DataFrame, save_path: str | Path, title: str = "Accuracy vs. Sensor Budget") -> Path:
    """Plot validation and test accuracy vs sensor budget k with mean ± std error bars."""
    df = _filter_methods(agg_df)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    full_rows = df[df["method"] == "full"]

    for ax, (prefix, ptitle) in zip(axes, [("val_accuracy", "Validation Accuracy"), ("test_accuracy", "Test Accuracy")]):
        mcol, scol = f"{prefix}_mean", f"{prefix}_std"
        if not full_rows.empty and mcol in full_rows:
            fm = float(full_rows[mcol].iloc[0])
            fs = float(full_rows[scol].iloc[0]) if scol in full_rows else 0.0
            ax.axhline(fm, color="#2ca02c", linestyle="--", linewidth=1.8, label=f"Full Pixels ({fm:.3f})")
            if np.isfinite(fs) and fs > 0:
                ax.axhspan(fm - fs, fm + fs, color="#2ca02c", alpha=0.10)
        for method, grp in df[df["method"] != "full"].groupby("method", sort=False):
            g, st = grp.sort_values("k"), _style(str(method))
            yerr = np.nan_to_num(g[scol].to_numpy(), nan=0.0) if scol in g else None
            ax.errorbar(
                g["k"].to_numpy(), g[mcol].to_numpy(), yerr=yerr,
                marker=st["marker"], color=st["color"], linewidth=1.9, markersize=5.5, capsize=3, label=st["label"],
            )
        _style_ax(ax, xlabel="Sensor Budget (k)", title=ptitle)
        ymin = max(0.0, float(np.nanmin(df[mcol].to_numpy())) - 0.08) if not df.empty else 0.0
        ax.set_ylim(min(ymin, 0.45), 1.02)

    axes[0].set_ylabel("Accuracy", fontsize=10.5)
    return _finish_fig(fig, save_path, title, legend_ax=axes[1], ncol=4)


def plot_robustness_curves(
    rob_agg_df: pd.DataFrame, save_path: str | Path,
    title: str = "MNIST 10-Class Robustness at k = 40 (5 Seeds)", methods: Sequence[str] | None = None,
) -> Path:
    """Plot corrupted accuracy and Δ accuracy vs severity across corruption families."""
    allowed = tuple(METHOD_STYLES) if methods is None else methods
    df = _filter_methods(rob_agg_df, methods=allowed)
    corruptions = list(dict.fromkeys(df["corruption"].tolist()))
    if not corruptions:
        return Path(save_path)

    ncols = len(corruptions)
    fig, axes = plt.subplots(2, ncols, figsize=(3.5 * ncols, 6.6), sharex="col")
    axes = axes[:, None] if ncols == 1 else axes

    for ci, cname in enumerate(corruptions):
        sub, ax_t, ax_b = df[df["corruption"] == cname], axes[0, ci], axes[1, ci]
        for method, grp in sub.groupby("method", sort=False):
            g, st = grp.sort_values("severity"), _style(str(method))
            sev = g["severity"].to_numpy()
            kw: dict[str, Any] = {
                "color": st["color"], "marker": st["marker"],
                "linewidth": 1.8, "markersize": 4.8, "capsize": 2.5, "label": st["label"],
            }
            ax_t.errorbar(sev, g["corrupted_accuracy_mean"].to_numpy(), yerr=np.nan_to_num(g["corrupted_accuracy_std"].to_numpy(), nan=0.0), **kw)
            ax_b.errorbar(sev, g["delta_accuracy_mean"].to_numpy(), yerr=np.nan_to_num(g["delta_accuracy_std"].to_numpy(), nan=0.0), **kw)
        ax_b.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
        _style_ax(ax_t, title=cname.replace("_", " ").title(), grid_axis="both")
        _style_ax(ax_b, xlabel="Severity", grid_axis="both")

    axes[0, 0].set_ylabel("Corrupted Test Accuracy", fontsize=10)
    axes[1, 0].set_ylabel(r"$\Delta$ Accuracy vs Clean", fontsize=10)
    return _finish_fig(fig, save_path, title, legend_ax=axes[0, 0], ncol=4)
