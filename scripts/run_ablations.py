#!/usr/bin/env python3
"""MNIST 10-Class diagnostic ablation suite (A, C, D, E) for SSPOC and Spatial Min-Dist."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cvxpy as cp
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sspoc_reg.classifiers import fit_downstream_classifier
from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import PCABasis, fit_pca, project
from sspoc_reg.regularizers import greedy_min_distance_indices, pairwise_distance_matrix
from sspoc_reg.selection import build_selection_result, select_random_k
from sspoc_reg.sspoc import DEFAULT_SOLVERS, SSPOCSolution, solve_sspoc
from sspoc_reg.utils.data import DatasetSplit, load_mnist
from sspoc_reg.utils.metrics import (
    compute_classification_metrics,
    compute_heldout_redundancy,
    compute_spatial_metrics,
)

SEEDS, BUDGETS, SPLIT, IMAGE_SHAPE = (42, 0, 1, 2, 3), (10, 20, 40, 80), (6000, 2000, 2000), (28, 28)
MLP_KW: dict[str, Any] = {"mlp_hidden_layer_sizes": (100,), "mlp_max_iter": 500}


@dataclass
class SeedBundle:
    seed: int
    ds: DatasetSplit
    basis: PCABasis
    W: np.ndarray
    sol_eq: SSPOCSolution
    sol_rel005: SSPOCSolution


def _solve_entrywise_l1_eq(Psi: np.ndarray, W: np.ndarray) -> np.ndarray:
    S = cp.Variable((Psi.shape[0], W.shape[1]))
    prob = cp.Problem(cp.Minimize(cp.norm1(S)), [Psi.T @ S == W])
    installed = set(cp.installed_solvers())
    for solver in [s for s in DEFAULT_SOLVERS if s in installed] or [None]:
        try:
            prob.solve(solver=solver, verbose=False) if solver else prob.solve(verbose=False)
            if prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                return np.asarray(S.value, dtype=np.float64)
        except (cp.SolverError, ValueError, RuntimeError):
            continue
    raise RuntimeError("Entrywise L1 CVXPY solve failed across all solvers.")


def _eval_subset(ds: DatasetSplit, idx: np.ndarray, seed: int, fit_mlp: bool = True) -> dict[str, float]:
    X_tr, X_val, X_te = ds.X_train[:, idx], ds.X_val[:, idx], ds.X_test[:, idx]
    lda_m = fit_downstream_classifier("lda", X_tr, ds.y_train, seed=seed)
    mlp_te = float("nan")
    if fit_mlp:
        mlp_m = fit_downstream_classifier("mlp", X_tr, ds.y_train, seed=seed, **MLP_KW)
        mlp_te = compute_classification_metrics(ds.y_test, mlp_m.predict(X_te))["accuracy"]
    sp, red = compute_spatial_metrics(idx, ds.image_shape), compute_heldout_redundancy(ds.X_test, idx)
    return {
        "lda_val": compute_classification_metrics(ds.y_val, lda_m.predict(X_val))["accuracy"],
        "lda_test": compute_classification_metrics(ds.y_test, lda_m.predict(X_te))["accuracy"],
        "mlp_test": mlp_te, "min_dist": sp["spatial_min_dist"], "mean_dist": sp["spatial_mean_dist"],
        "redundancy": float(red["redundancy_mean_abs_corr"]), "dead_pixels": float(np.sum(np.std(X_tr, axis=0) <= 1e-12)),
    }


def _load_bundles(cache_dir: str) -> list[SeedBundle]:
    out: list[SeedBundle] = []
    for seed in SEEDS:
        ds = load_mnist(classes=tuple(range(10)), split=SPLIT, seed=seed, scale_unit=True, cache_dir=cache_dir)
        basis = fit_pca(ds.X_train, rank=20)
        W = fit_lda(project(ds.X_train, basis), ds.y_train, shrinkage=1e-4, cross_check_sklearn=False).W
        out.append(SeedBundle(seed, ds, basis, W, solve_sspoc(basis.Psi, W, mode="equality"), solve_sspoc(basis.Psi, W, mode="relaxed", lam=5e-3)))
    return out


def _save_agg(
    rows: list[dict[str, Any]], group_cols: list[str], mean_std: tuple[str, ...], means: tuple[str, ...],
    out_dir: Path, stem: str, extra: dict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{stem}_per_seed.csv", index=False)
    spec: dict[str, tuple[str, str]] = {**(extra or {}), **{f"{c}_mean": (c, "mean") for c in mean_std + means}, **{f"{c}_std": (c, "std") for c in mean_std}}
    summ = df.groupby(group_cols, as_index=False, sort=False).agg(**spec)
    summ.to_csv(out_dir / f"{stem}_summary.csv", index=False)
    return summ


def _style_ax(ax: plt.Axes, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_fig(fig: plt.Figure, path: Path, title: str, legend_ax: plt.Axes | None = None, ncol: int = 3) -> None:
    if legend_ax is not None:
        h, lbl = legend_ax.get_legend_handles_labels()
        fig.legend(h, lbl, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=ncol, fontsize=9.2, frameon=False)
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_lda_mlp_curves(summ: pd.DataFrame, specs: list[tuple[str, str, str, str, str]], title: str, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for ax, (col, ptitle) in zip(axes, [("lda_test_mean", "Refit LDA (Linear)"), ("mlp_test_mean", "Downstream MLP (100,) (Nonlinear)")]):
        for v, lbl, c, m, ls in specs:
            g = summ[summ["variant"] == v].sort_values("k")
            ax.plot(g["k"], g[col], color=c, marker=m, linestyle=ls, linewidth=2.1, markersize=6, label=lbl)
        ax.set_xticks(BUDGETS)
        _style_ax(ax, "Sensor Budget (k)", "Mean Test Accuracy (5 seeds)", ptitle)
    _save_fig(fig, save_path, title, legend_ax=axes[0], ncol=3)


def run_ablation_a(bundles: list[SeedBundle], out_dir: Path, D_euc: np.ndarray) -> pd.DataFrame:
    rows = []
    for b in bundles:
        chi, S_l1, S_eq = b.basis.Psi @ b.W, _solve_entrywise_l1_eq(b.basis.Psi, b.W), b.sol_eq.weights
        variants: list[tuple[str, np.ndarray, np.ndarray, bool]] = [
            ("Direct_PsiW", chi, np.linalg.norm(chi, axis=1), True), ("Entrywise_L1_Eq", S_l1, np.linalg.norm(S_l1, axis=1), True),
            ("SSPOC_L21_Eq_L2Score", S_eq, np.linalg.norm(S_eq, axis=1), True), ("SSPOC_L21_Eq_L1Score", S_eq, np.sum(np.abs(S_eq), axis=1), True),
            ("SSPOC_L21_Eq_MaxScore", S_eq, np.max(np.abs(S_eq), axis=1), True),
        ]
        for lam in (1e-4, 1e-3, 5e-3, 1e-2, 5e-2):
            S_r = b.sol_rel005.weights if lam == 5e-3 else solve_sspoc(b.basis.Psi, b.W, mode="relaxed", lam=lam).weights
            variants.append((f"SSPOC_L21_Rel_{lam:g}", S_r, np.linalg.norm(S_r, axis=1), lam in (5e-3, 1e-2)))
        for vname, weights, scores, do_mlp in variants:
            supp = int(np.sum(np.linalg.norm(weights, axis=1) > 1e-6))
            for k in BUDGETS:
                idx = greedy_min_distance_indices(scores, k, D_euc, 0.0)
                assert idx is not None
                sel = build_selection_result(idx, weights, b.basis.Psi, b.W, refit=True)
                rows.append({"seed": b.seed, "variant": vname, "k": k, "support_raw": supp, "fidelity_refit": sel.fidelity_refit, **_eval_subset(b.ds, idx, b.seed, fit_mlp=do_mlp)})
    return _save_agg(rows, ["variant", "k"], ("lda_test", "mlp_test"), ("lda_val", "support_raw", "fidelity_refit", "min_dist", "redundancy"), out_dir, "ablation_a")


def run_ablation_c(bundles: list[SeedBundle], out_dir: Path, D_euc: np.ndarray) -> pd.DataFrame:
    rows = []
    for b in bundles:
        scores = np.linalg.norm(b.sol_eq.weights, axis=1)
        for mname, d_min in (("SSPOC", 0.0), ("Spatial_MinDist_2.0", 2.0)):
            for k in BUDGETS:
                idx = greedy_min_distance_indices(scores, k, D_euc, d_min)
                assert idx is not None
                sel = build_selection_result(idx, b.sol_eq.weights, b.basis.Psi, b.W, refit=True)
                assert sel.weights_refit is not None
                X_tr, X_te, mu = b.ds.X_train[:, idx], b.ds.X_test[:, idx], b.basis.mean[idx]
                m_t = fit_downstream_classifier("sspoc_direct", X_tr, b.ds.y_train, seed=b.seed, pca_mean_subset=mu, sensor_weights_subset=sel.weights_truncated[idx])
                m_r = fit_downstream_classifier("sspoc_direct", X_tr, b.ds.y_train, seed=b.seed, pca_mean_subset=mu, sensor_weights_subset=sel.weights_refit[idx])
                ev = _eval_subset(b.ds, idx, b.seed)
                rows.append({
                    "seed": b.seed, "method": mname, "k": k, "retrained_lda": ev["lda_test"], "retrained_mlp": ev["mlp_test"],
                    "direct_trunc": compute_classification_metrics(b.ds.y_test, m_t.predict(X_te))["accuracy"],
                    "direct_refit": compute_classification_metrics(b.ds.y_test, m_r.predict(X_te))["accuracy"],
                    "fid_trunc": sel.fidelity_truncated, "fid_refit": sel.fidelity_refit,
                })
    return _save_agg(rows, ["method", "k"], ("direct_trunc", "direct_refit", "retrained_lda", "retrained_mlp"), ("fid_trunc", "fid_refit"), out_dir, "ablation_c")


def plot_ablation_c(summ: pd.DataFrame, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), sharey=True)
    curves = [
        ("direct_trunc_mean", "SSPOC Direct (Truncated, No Refit)", "#7f7f7f", "x", ":"),
        ("direct_refit_mean", "SSPOC Direct (LS Refit on Support)", "#17becf", "s", "-."),
        ("retrained_lda_mean", r"Retrained Linear LDA on $X_\Omega$", "#1f77b4", "o", "-"),
        ("retrained_mlp_mean", r"Retrained Nonlinear MLP (100,) on $X_\Omega$", "#e67e22", "^", "-"),
    ]
    for ax, (m, ptitle) in zip(axes, [("SSPOC", "Standard SSPOC (L2,1) Sensors"), ("Spatial_MinDist_2.0", "Spatial Min-Dist (d_min = 2.0) Sensors")]):
        g = summ[summ["method"] == m].sort_values("k")
        for col, lbl, c, mk, ls in curves:
            ax.plot(g["k"], g[col], color=c, marker=mk, linestyle=ls, linewidth=2.1, markersize=6, label=lbl)
        ax.set_xticks(BUDGETS)
        _style_ax(ax, "Sensor Budget (k)", "Mean Test Accuracy (5 seeds)" if m == "SSPOC" else "", ptitle)
    _save_fig(fig, save_path, "Ablation C: Support-Restricted LS Refit vs. Retrained Classifiers", legend_ax=axes[0], ncol=2)


def run_ablation_d(bundles: list[SeedBundle], out_dir: Path, D_euc: np.ndarray) -> pd.DataFrame:
    d_rows, m_rows = [], []
    nan_ev = {"lda_test": np.nan, "mlp_test": np.nan, "min_dist": np.nan, "mean_dist": np.nan, "redundancy": np.nan, "dead_pixels": np.nan}
    for b in bundles:
        scores = np.linalg.norm(b.sol_eq.weights, axis=1)
        for d_min in (0.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            for k in BUDGETS:
                idx = greedy_min_distance_indices(scores, k, D_euc, d_min)
                d_rows.append({"seed": b.seed, "d_min": d_min, "k": k, "feasible": float(idx is not None), **(_eval_subset(b.ds, idx, b.seed) if idx is not None else nan_ev)})
    d_summ = _save_agg(d_rows, ["d_min", "k"], ("lda_test", "mlp_test"), ("mean_dist", "redundancy", "dead_pixels"), out_dir, "ablation_d_dmin",
                       extra={"feasible_rate": ("feasible", "mean"), "actual_min_dist_mean": ("min_dist", "mean")})

    for metric in ("euclidean", "cityblock", "chebyshev"):
        D_m = D_euc if metric == "euclidean" else pairwise_distance_matrix(IMAGE_SHAPE, metric=metric)
        for b in bundles:
            scores = np.linalg.norm(b.sol_eq.weights, axis=1)
            for d_min in (2.0, 3.0):
                for k in BUDGETS:
                    idx = greedy_min_distance_indices(scores, k, D_m, d_min)
                    if idx is not None:
                        ev = _eval_subset(b.ds, idx, b.seed)
                        m_rows.append({"seed": b.seed, "metric": metric, "d_min": d_min, "k": k, "euc_min_dist": ev["min_dist"], **ev})
    _save_agg(m_rows, ["metric", "d_min", "k"], ("lda_test", "mlp_test"), ("euc_min_dist", "redundancy", "dead_pixels"), out_dir, "ablation_d_metrics")
    return d_summ


def plot_ablation_d(d_summ: pd.DataFrame, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5))
    colors = {10: ("#1f77b4", "o"), 20: ("#ff7f0e", "s"), 40: ("#2ca02c", "^"), 80: ("#d62728", "D")}
    for ax, (col, ylabel, title) in zip(axes, [
        ("lda_test_mean", "Mean LDA Test Accuracy", "A. Refit LDA Accuracy vs. d_min"),
        ("mlp_test_mean", "Mean MLP Test Accuracy", "B. Downstream MLP (100,) vs. d_min"),
        ("dead_pixels_mean", "Dead Margin Pixels Selected", "C. Zero-Variance Margin Spillover"),
    ]):
        for k in BUDGETS:
            g = d_summ[(d_summ["k"] == k) & d_summ[col].notna()].sort_values("d_min")
            ax.plot(g["d_min"], g[col], color=colors[k][0], marker=colors[k][1], linewidth=2.1, markersize=5.8, label=f"k = {k}")
        ax.set_xticks([0.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
        _style_ax(ax, "Minimum Euclidean Separation (d_min, px)", ylabel, title)
    _save_fig(fig, save_path, "Ablation D: Spatial Fine-Grained d_min Tradeoff & Over-Spreading Failure Boundary", legend_ax=axes[0], ncol=4)


def run_ablation_e(bundles: list[SeedBundle], out_dir: Path, D_euc: np.ndarray) -> pd.DataFrame:
    rows = []
    for b in bundles:
        for src, scores in [("SSPOC", np.linalg.norm(b.sol_eq.weights, axis=1)), ("Direct_PsiW", np.linalg.norm(b.basis.Psi @ b.W, axis=1)), ("Pixel_Variance", np.var(b.ds.X_train, axis=0))]:
            for d_min in (0.0, 2.0):
                for k in BUDGETS:
                    idx = greedy_min_distance_indices(scores, k, D_euc, d_min)
                    assert idx is not None
                    rows.append({"seed": b.seed, "source": src, "d_min": d_min, "variant": f"{src}_d{int(d_min)}", "k": k, **_eval_subset(b.ds, idx, b.seed)})
        rng = np.random.default_rng(b.seed * 1000 + 31)
        for d_min in (0.0, 2.0):
            for k in BUDGETS:
                draws = []
                for di in range(3):
                    idx = select_random_k(b.ds.n_features, k, rng) if d_min == 0.0 else greedy_min_distance_indices(rng.random(b.ds.n_features), k, D_euc, d_min)
                    assert idx is not None
                    draws.append(_eval_subset(b.ds, idx, b.seed + di))
                rows.append({"seed": b.seed, "source": "Random", "d_min": d_min, "variant": f"Random_d{int(d_min)}", "k": k, **{key: float(np.mean([d[key] for d in draws])) for key in draws[0]}})
    return _save_agg(rows, ["source", "d_min", "variant", "k"], ("lda_test", "mlp_test"), ("min_dist", "redundancy"), out_dir, "ablation_e")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or replot MNIST 10-Class diagnostic ablations (A, C, D, E).")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/spatial_sspoc_ablations"))
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--only", nargs="+", choices=["A", "C", "D", "E"], default=["A", "C", "D", "E"])
    parser.add_argument("--replot-only", action="store_true", help="Regenerate PNGs from existing summary CSVs.")
    args = parser.parse_args()

    out_dir, plots_dir = args.out_dir, args.out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    D_euc = pairwise_distance_matrix(IMAGE_SHAPE, metric="euclidean")
    bundles = [] if args.replot_only else _load_bundles(args.cache_dir)

    if "A" in args.only:
        s_a = pd.read_csv(out_dir / "ablation_a_summary.csv") if args.replot_only else run_ablation_a(bundles, out_dir, D_euc)
        _plot_lda_mlp_curves(s_a, [
            ("SSPOC_L21_Eq_L2Score", "SSPOC L2,1 (Eq, L2 score)", "#1f77b4", "o", "-"),
            ("SSPOC_L21_Eq_MaxScore", "SSPOC L2,1 (Eq, Max score)", "#17becf", "s", "--"),
            ("SSPOC_L21_Rel_0.005", "SSPOC L2,1 (Relaxed λ=5e-3)", "#2ca02c", "^", "-"),
            ("Entrywise_L1_Eq", "Entrywise L1 (No group coupling)", "#ff7f0e", "D", "-."),
            ("Direct_PsiW", r"Direct $\|\Psi W\|_2$ (No sparse solve)", "#d62728", "X", ":"),
        ], "Ablation A: Standard SSPOC Formulation, Group Coupling, & Scoring Rule", plots_dir / "ablation_a_sspoc_formulation.png")
    if "C" in args.only:
        plot_ablation_c(pd.read_csv(out_dir / "ablation_c_summary.csv") if args.replot_only else run_ablation_c(bundles, out_dir, D_euc), plots_dir / "ablation_c_refit_classifiers.png")
    if "D" in args.only:
        plot_ablation_d(pd.read_csv(out_dir / "ablation_d_dmin_summary.csv") if args.replot_only else run_ablation_d(bundles, out_dir, D_euc), plots_dir / "ablation_d_spatial_dmin_sweep.png")
    if "E" in args.only:
        s_e = pd.read_csv(out_dir / "ablation_e_summary.csv") if args.replot_only else run_ablation_e(bundles, out_dir, D_euc)
        _plot_lda_mlp_curves(s_e, [
            ("SSPOC_d2", "SSPOC + Spatial Min-Dist (d=2)", "#d62728", "^", "-"), ("SSPOC_d0", "SSPOC only (d=0)", "#1f77b4", "o", "--"),
            ("Direct_PsiW_d2", r"Direct $\|\Psi W\|_2$ + Spatial Min-Dist (d=2)", "#9467bd", "D", "-"),
            ("Pixel_Variance_d2", "Unsupervised Variance + Spatial Min-Dist (d=2)", "#2ca02c", "s", "-"),
            ("Random_d2", "Poisson-Disk Random (d=2)", "#ff7f0e", "P", "-."), ("Random_d0", "Pure Random (d=0)", "#7f7f7f", "x", ":"),
        ], "Ablation E: Base-Score Control — Is Spatial Min-Dist's Win from SSPOC or Pure Spatial Spread?", plots_dir / "ablation_e_spatial_base_controls.png")
    print(f"Done! Ablations ({','.join(args.only)}) saved to {out_dir}")


if __name__ == "__main__":
    main()
