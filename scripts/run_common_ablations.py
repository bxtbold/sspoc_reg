#!/usr/bin/env python3
"""Cross-dataset (MNIST & Fashion-MNIST) hyperparameter ablation for common SSPOC configs.

Strictly selects hyperparameters on the validation split (`X_val, y_val`) across
3 stratified seeds (`[42, 0, 1]`) and 4 sensor budgets (`[10, 20, 40, 80]`),
evaluating both linear LDA and nonlinear MLP (100,) classifiers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import fit_pca, project
from sspoc_reg.regularizers import (
    compute_train_correlation_matrix,
    greedy_min_distance_indices,
    pairwise_distance_matrix,
    solve_redundancy_pairwise_sspoc,
)
from sspoc_reg.selection import sensor_importance_scores
from sspoc_reg.sspoc import solve_sspoc
from sspoc_reg.utils.data import DatasetSplit, load_dataset

DATASETS = ("mnist", "fashion_mnist")
SEEDS = (42, 0, 1)
BUDGETS = (10, 20, 40, 80)
SPLIT = (6000, 2000, 2000)
IMAGE_SHAPE = (28, 28)

PCA_RANKS = (10, 20, 30, 40, 60)
L1_PENALTIES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
D_MINS = (1.2, 2.0, 2.2, 2.5, 3.0)
CORR_LAMS = (1e-3, 5e-3, 1e-2)
CORR_BETAS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def _select_indices(weights: np.ndarray, k: int, D_euc: np.ndarray, d_min: float = 0.0) -> np.ndarray | None:
    return greedy_min_distance_indices(sensor_importance_scores(weights), k, D_euc, d_min)


def _eval_val_and_test(ds: DatasetSplit, idx: np.ndarray, seed: int) -> dict[str, float]:
    X_tr, X_val, X_te = ds.X_train[:, idx], ds.X_val[:, idx], ds.X_test[:, idx]
    lda = LinearDiscriminantAnalysis().fit(X_tr, ds.y_train)
    mlp = MLPClassifier(
        hidden_layer_sizes=(100,), max_iter=1000, early_stopping=True, random_state=seed
    ).fit(X_tr, ds.y_train)
    lda_val = float(lda.score(X_val, ds.y_val))
    mlp_val = float(mlp.score(X_val, ds.y_val))
    return {
        "lda_val": lda_val,
        "mlp_val": mlp_val,
        "mean_val": 0.5 * (lda_val + mlp_val),
        "lda_test": float(lda.score(X_te, ds.y_test)),
        "mlp_test": float(mlp.score(X_te, ds.y_test)),
    }


def _rank_candidates(
    df: pd.DataFrame, param_cols: list[str], baseline_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Aggregate mean validation scores across datasets, seeds, and budgets."""
    work = df.copy()
    if baseline_df is not None:
        base = baseline_df[["dataset", "seed", "k", "lda_val", "mlp_val", "mean_val"]].rename(
            columns={"lda_val": "b_lda", "mlp_val": "b_mlp", "mean_val": "b_mean"}
        )
        work = work.merge(base, on=["dataset", "seed", "k"], how="left")
        work["delta_lda_val"] = 100.0 * (work["lda_val"] - work["b_lda"])
        work["delta_mlp_val"] = 100.0 * (work["mlp_val"] - work["b_mlp"])
        work["delta_mean_val"] = 100.0 * (work["mean_val"] - work["b_mean"])

    # Per-dataset averages first so both datasets receive equal 50/50 weight
    per_ds = work.groupby([*param_cols, "dataset"], as_index=False).mean(numeric_only=True)
    agg = per_ds.groupby(param_cols, as_index=False).mean(numeric_only=True)
    for ds_name in DATASETS:
        sub = per_ds[per_ds["dataset"] == ds_name][[*param_cols, "lda_val", "mlp_val", "mean_val"]]
        sub = sub.rename(
            columns={
                "lda_val": f"{ds_name}_lda_val",
                "mlp_val": f"{ds_name}_mlp_val",
                "mean_val": f"{ds_name}_mean_val",
            }
        )
        agg = agg.merge(sub, on=param_cols, how="left")
    sort_col = "delta_mean_val" if baseline_df is not None else "mean_val"
    return agg.sort_values(sort_col, ascending=False).reset_index(drop=True)


def _plot_ablation_summary(
    rank_df: pd.DataFrame,
    l1_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    best: dict[str, Any],
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    ds_colors = {"mnist": "#2563eb", "fashion_mnist": "#dc2626"}
    ds_labels = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}

    # 1. PCA Rank ablation (mean val = 0.5*(LDA+MLP))
    ax = axes[0, 0]
    for ds_name in DATASETS:
        g = rank_df[rank_df["dataset"] == ds_name].groupby("pca_rank", as_index=False).mean(numeric_only=True)
        ax.plot(g["pca_rank"], 100 * g["lda_val"], color=ds_colors[ds_name], marker="o", ls="--", lw=1.7, label=f"{ds_labels[ds_name]} LDA")
        ax.plot(g["pca_rank"], 100 * g["mlp_val"], color=ds_colors[ds_name], marker="s", ls="-", lw=2.0, label=f"{ds_labels[ds_name]} MLP")
    ax.axvline(best["pca_rank"], color="#16a34a", ls=":", lw=1.8, label=f"Best r={best['pca_rank']}")
    ax.set_xticks(PCA_RANKS)
    ax.set(xlabel="PCA Rank (r)", ylabel="Mean Val Accuracy (%)", title="A. Shared Backbone: PCA Rank (r)")
    ax.legend(fontsize=8, frameon=False, ncol=2)

    # 2. SSPOC + L1 penalty ablation (delta vs baseline)
    ax = axes[0, 1]
    base_sub = rank_df[rank_df["pca_rank"] == best["pca_rank"]][["dataset", "seed", "k", "mean_val"]].rename(columns={"mean_val": "b_mean"})
    l1_m = l1_df.merge(base_sub, on=["dataset", "seed", "k"])
    l1_m["delta"] = 100 * (l1_m["mean_val"] - l1_m["b_mean"])
    x_l1 = np.arange(len(L1_PENALTIES))
    for ds_name in DATASETS:
        g = l1_m[l1_m["dataset"] == ds_name].groupby("l1_penalty", as_index=False)["delta"].mean()
        ax.plot(x_l1, g["delta"], color=ds_colors[ds_name], marker="o", lw=2.0, label=ds_labels[ds_name])
    comb = l1_m.groupby(["l1_penalty", "dataset"], as_index=False)["delta"].mean().groupby("l1_penalty", as_index=False)["delta"].mean()
    ax.plot(x_l1, comb["delta"], color="#111827", marker="D", ls="--", lw=2.2, label="Combined Avg")
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.3)
    best_l1_idx = list(L1_PENALTIES).index(best["l1_penalty"])
    ax.axvline(best_l1_idx, color="#16a34a", ls=":", lw=1.8, label=f"Best λ₁={best['l1_penalty']:g}")
    ax.set_xticks(x_l1, [f"{v:g}" for v in L1_PENALTIES])
    ax.set(xlabel=r"Entrywise L1 Penalty ($\lambda_1$)", ylabel="Val Gain vs. SSPOC (% pts)", title="B. SSPOC + L1 Penalty Sweep")
    ax.legend(fontsize=8, frameon=False)

    # 3. Spatial Min-Dist d_min ablation (only feasible candidates)
    ax = axes[1, 0]
    sp_feas = spatial_df[spatial_df["feasible"] == 1.0].copy()
    sp_m = sp_feas.merge(base_sub, on=["dataset", "seed", "k"])
    sp_m["delta"] = 100 * (sp_m["mean_val"] - sp_m["b_mean"])
    feas_rates = spatial_df.groupby("d_min")["feasible"].mean()
    plot_dmins = [d for d in D_MINS if feas_rates.get(d, 0.0) >= 1.0]
    x_sp = np.arange(len(plot_dmins))
    for ds_name in DATASETS:
        g = sp_m[(sp_m["dataset"] == ds_name) & (sp_m["d_min"].isin(plot_dmins))].groupby("d_min", as_index=False)["delta"].mean()
        ax.plot(x_sp, g["delta"], color=ds_colors[ds_name], marker="^", lw=2.0, label=ds_labels[ds_name])
    comb_sp = (
        sp_m[sp_m["d_min"].isin(plot_dmins)]
        .groupby(["d_min", "dataset"], as_index=False)["delta"]
        .mean()
        .groupby("d_min", as_index=False)["delta"]
        .mean()
    )
    ax.plot(x_sp, comb_sp["delta"], color="#111827", marker="D", ls="--", lw=2.2, label="Combined Avg")
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.3)
    best_d_idx = plot_dmins.index(best["d_min"])
    ax.axvline(best_d_idx, color="#16a34a", ls=":", lw=1.8, label=f"Best d_min={best['d_min']:g}")
    ax.set_xticks(x_sp, [f"{v:g}" for v in plot_dmins])
    ax.set(xlabel=r"Min Euclidean Distance ($d_{\min}$, px)", ylabel="Val Gain vs. SSPOC (% pts)", title="C. Spatial Min-Dist Radius Sweep (Feasible)")
    ax.legend(fontsize=8, frameon=False)

    # 4. Corr-Pairwise (lam x beta) combined heatmap
    ax = axes[1, 1]
    cp_m = corr_df.merge(base_sub, on=["dataset", "seed", "k"])
    cp_m["delta"] = 100 * (cp_m["mean_val"] - cp_m["b_mean"])
    piv = (
        cp_m.groupby(["lam", "beta", "dataset"], as_index=False)["delta"]
        .mean()
        .groupby(["lam", "beta"], as_index=False)["delta"]
        .mean()
        .pivot(index="lam", columns="beta", values="delta")
    )
    mat = piv.to_numpy(dtype=np.float64)
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")
    mid = 0.5 * (float(np.nanmin(mat)) + float(np.nanmax(mat)))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            is_best = (float(piv.index[i]) == best["corr_lam"]) and (float(piv.columns[j]) == best["corr_beta"])
            txt = f"{mat[i, j]:+.2f}*" if is_best else f"{mat[i, j]:+.2f}"
            ax.text(
                j, i, txt, ha="center", va="center",
                fontsize=8.5, fontweight="bold" if is_best else "normal",
                color="black" if mat[i, j] >= mid else "white",
            )
    ax.set_xticks(range(len(piv.columns)), [f"{float(c):g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{float(r):g}" for r in piv.index])
    ax.set(
        xlabel=r"Correlation Penalty ($\beta$)",
        ylabel=r"Row-Sparsity Weight ($\lambda$)",
        title="D. Corr-Pairwise Combined Val Gain (% pts, * = Best)",
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax_s in axes.ravel()[:3]:
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)
        ax_s.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Cross-Dataset Validation Ablations (MNIST + Fashion-MNIST, 3 Seeds, k ∈ {10, 20, 40, 80})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-dataset common-parameter ablations for MNIST and Fashion-MNIST.")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/common_ablations"))
    parser.add_argument("--resume", action="store_true", help="Reuse existing stage CSVs if already present.")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    D_euc = pairwise_distance_matrix(IMAGE_SHAPE, metric="euclidean")

    # Load both datasets across all 3 seeds once
    splits: dict[tuple[str, int], DatasetSplit] = {}
    for ds_name in DATASETS:
        for seed in SEEDS:
            splits[(ds_name, seed)] = load_dataset(
                ds_name, classes=tuple(range(10)), split=SPLIT, seed=seed, cache_dir=args.cache_dir
            )

    # 1. Shared PCA rank ablation (baseline SSPOC)
    print("=== Stage 1: Shared Backbone PCA Rank Ablation ===")
    rank_csv = out_dir / "ablation_pca_rank_per_seed.csv"
    cached_base: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if args.resume and rank_csv.exists():
        rank_df = pd.read_csv(rank_csv)
    else:
        rank_rows: list[dict[str, Any]] = []
        for ds_name in DATASETS:
            for seed in SEEDS:
                ds = splits[(ds_name, seed)]
                for r in PCA_RANKS:
                    basis = fit_pca(ds.X_train, rank=r)
                    W = fit_lda(project(ds.X_train, basis), ds.y_train, shrinkage=1e-4, cross_check_sklearn=False).W
                    sol = solve_sspoc(basis.Psi, W, mode="equality")
                    cached_base[(ds_name, seed, r)] = (basis.Psi, W, sol.weights)
                    for k in BUDGETS:
                        idx = _select_indices(sol.weights, k, D_euc, d_min=0.0)
                        assert idx is not None
                        rank_rows.append({"dataset": ds_name, "seed": seed, "pca_rank": r, "k": k, **_eval_val_and_test(ds, idx, seed)})
        rank_df = pd.DataFrame(rank_rows)
        rank_df.to_csv(rank_csv, index=False)

    rank_summary = _rank_candidates(rank_df, ["pca_rank"])
    rank_summary.to_csv(out_dir / "ablation_pca_rank_summary.csv", index=False)
    best_r = int(rank_summary.loc[0, "pca_rank"])
    print(rank_summary[["pca_rank", "mnist_lda_val", "mnist_mlp_val", "fashion_mnist_lda_val", "fashion_mnist_mlp_val", "mean_val"]].to_string(index=False))
    print(f"--> Best common pca_rank = {best_r}\n")

    # Ensure cached_base is populated for best_r when resuming
    for ds_name in DATASETS:
        for seed in SEEDS:
            if (ds_name, seed, best_r) not in cached_base:
                ds = splits[(ds_name, seed)]
                basis = fit_pca(ds.X_train, rank=best_r)
                W = fit_lda(project(ds.X_train, basis), ds.y_train, shrinkage=1e-4, cross_check_sklearn=False).W
                sol = solve_sspoc(basis.Psi, W, mode="equality")
                cached_base[(ds_name, seed, best_r)] = (basis.Psi, W, sol.weights)

    base_r_df = rank_df[rank_df["pca_rank"] == best_r].copy()

    # 2. SSPOC + L1 ablation at best_r
    print(f"=== Stage 2: SSPOC + L1 Penalty Ablation (r={best_r}) ===")
    l1_csv = out_dir / "ablation_l1_per_seed.csv"
    if args.resume and l1_csv.exists():
        l1_df = pd.read_csv(l1_csv)
    else:
        l1_rows: list[dict[str, Any]] = []
        for ds_name in DATASETS:
            for seed in SEEDS:
                ds = splits[(ds_name, seed)]
                Psi, W, _ = cached_base[(ds_name, seed, best_r)]
                for l1_pen in L1_PENALTIES:
                    sol = solve_sspoc(Psi, W, mode="equality", l1_penalty=l1_pen)
                    for k in BUDGETS:
                        idx = _select_indices(sol.weights, k, D_euc, d_min=0.0)
                        assert idx is not None
                        l1_rows.append({"dataset": ds_name, "seed": seed, "l1_penalty": l1_pen, "k": k, **_eval_val_and_test(ds, idx, seed)})
        l1_df = pd.DataFrame(l1_rows)
        l1_df.to_csv(l1_csv, index=False)

    l1_summary = _rank_candidates(l1_df, ["l1_penalty"], baseline_df=base_r_df)
    l1_summary.to_csv(out_dir / "ablation_l1_summary.csv", index=False)
    best_l1 = float(l1_summary.loc[0, "l1_penalty"])
    print(l1_summary[["l1_penalty", "delta_lda_val", "delta_mlp_val", "delta_mean_val", "mnist_mean_val", "fashion_mnist_mean_val"]].to_string(index=False))
    print(f"--> Best common l1_penalty = {best_l1:g}\n")

    # 3. Spatial Min-Dist d_min ablation at best_r
    print(f"=== Stage 3: Spatial Min-Dist Radius Ablation (r={best_r}) ===")
    spatial_csv = out_dir / "ablation_spatial_per_seed.csv"
    nan_metrics = {"lda_val": np.nan, "mlp_val": np.nan, "mean_val": np.nan, "lda_test": np.nan, "mlp_test": np.nan}
    if args.resume and spatial_csv.exists():
        spatial_df = pd.read_csv(spatial_csv)
    else:
        spatial_rows: list[dict[str, Any]] = []
        for ds_name in DATASETS:
            for seed in SEEDS:
                ds = splits[(ds_name, seed)]
                _, _, S_base = cached_base[(ds_name, seed, best_r)]
                for d_min in D_MINS:
                    for k in BUDGETS:
                        idx = _select_indices(S_base, k, D_euc, d_min=d_min)
                        metrics = _eval_val_and_test(ds, idx, seed) if idx is not None else nan_metrics
                        spatial_rows.append({"dataset": ds_name, "seed": seed, "d_min": d_min, "k": k, "feasible": float(idx is not None), **metrics})
        spatial_df = pd.DataFrame(spatial_rows)
        spatial_df.to_csv(spatial_csv, index=False)

    feas_rates = spatial_df.groupby("d_min")["feasible"].mean()
    valid_dmins = [d for d in D_MINS if feas_rates.get(d, 0.0) >= 1.0]
    spatial_summary = _rank_candidates(spatial_df[spatial_df["d_min"].isin(valid_dmins)], ["d_min"], baseline_df=base_r_df)
    spatial_summary["feasible_rate"] = spatial_summary["d_min"].map(feas_rates)
    spatial_summary.to_csv(out_dir / "ablation_spatial_summary.csv", index=False)
    best_dmin = float(spatial_summary.loc[0, "d_min"])
    print(spatial_summary[["d_min", "feasible_rate", "delta_lda_val", "delta_mlp_val", "delta_mean_val", "mnist_mean_val", "fashion_mnist_mean_val"]].to_string(index=False))
    infeasible = [d for d in D_MINS if d not in valid_dmins]
    if infeasible:
        print(f"    (Excluded infeasible at k=80: {infeasible})")
    print(f"--> Best common d_min = {best_dmin:g}\n")

    # 4. Corr-Pairwise (lam, beta) ablation at best_r
    print(f"=== Stage 4: Corr-Pairwise (lam, beta) Ablation (r={best_r}) ===")
    corr_csv = out_dir / "ablation_corr_per_seed.csv"
    if args.resume and corr_csv.exists():
        corr_df = pd.read_csv(corr_csv)
    else:
        corr_rows: list[dict[str, Any]] = []
        for ds_name in DATASETS:
            for seed in SEEDS:
                ds = splits[(ds_name, seed)]
                Psi, W, _ = cached_base[(ds_name, seed, best_r)]
                C_train, _ = compute_train_correlation_matrix(ds.X_train)
                for lam in CORR_LAMS:
                    ws = solve_sspoc(Psi, W, mode="relaxed", lam=lam).weights
                    for beta in CORR_BETAS:
                        sol = solve_redundancy_pairwise_sspoc(
                            Psi, W, C_train, lam=lam, beta=beta, n_restarts=2, seed=seed, warm_start=ws
                        )
                        for k in BUDGETS:
                            idx = _select_indices(sol.weights, k, D_euc, d_min=0.0)
                            assert idx is not None
                            corr_rows.append(
                                {"dataset": ds_name, "seed": seed, "lam": lam, "beta": beta, "k": k, **_eval_val_and_test(ds, idx, seed)}
                            )
        corr_df = pd.DataFrame(corr_rows)
        corr_df.to_csv(corr_csv, index=False)
    corr_summary = _rank_candidates(corr_df, ["lam", "beta"], baseline_df=base_r_df)
    corr_summary.to_csv(out_dir / "ablation_corr_summary.csv", index=False)
    best_lam = float(corr_summary.loc[0, "lam"])
    best_beta = float(corr_summary.loc[0, "beta"])
    print(corr_summary.head(10)[["lam", "beta", "delta_lda_val", "delta_mlp_val", "delta_mean_val", "mnist_mean_val", "fashion_mnist_mean_val"]].to_string(index=False))
    print(f"--> Best common corr_pairwise: lam={best_lam:g}, beta={best_beta:g}\n")

    best_config = {
        "datasets": list(DATASETS),
        "seeds": list(SEEDS),
        "budgets": list(BUDGETS),
        "selection_metric": "equal_weight_mean_val_acc_across_datasets_budgets_and_LDA_MLP",
        "pca_rank": best_r,
        "l1_penalty": best_l1,
        "d_min": best_dmin,
        "corr_lam": best_lam,
        "corr_beta": best_beta,
    }
    (out_dir / "best_common_config.json").write_text(json.dumps(best_config, indent=2) + "\n", encoding="utf-8")
    _plot_ablation_summary(rank_df, l1_df, spatial_df, corr_df, best_config, out_dir / "common_ablations_summary.png")
    print(f"Saved best config and plots to {out_dir}")


if __name__ == "__main__":
    main()
