#!/usr/bin/env python3
"""Generate matching baselines and 4 clean 300-dpi figures for the ME 570 final report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import rotate as nd_rotate
from scipy.ndimage import shift as nd_shift
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

from sspoc_reg import SSPOC
from sspoc_reg.selection import select_random_k
from sspoc_reg.utils.corruptions import add_gaussian_noise
from sspoc_reg.utils.data import load_dataset

ROOT = Path(__file__).resolve().parent.parent
COMMON_DIR = ROOT / "outputs" / "common_ablations"
ABL_DIR = ROOT / "outputs" / "spatial_sspoc_ablations"
ROB_CSV = ROOT / "outputs" / "mnist10_report" / "robustness_k40" / "robustness_aggregated.csv"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
CACHE_DIR = ROOT / "data_cache"

DATASETS = ("mnist", "fashion_mnist")
SEEDS = (42, 0, 1)
BUDGETS = (10, 20, 40, 80)
SPLIT = (6000, 2000, 2000)


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def compute_cross_dataset_baselines(out_csv: Path) -> pd.DataFrame:
    """Compute 3-seed Full Pixels and Random (5 draws/seed) baselines on both datasets."""
    if out_csv.exists():
        return pd.read_csv(out_csv)

    rows: list[dict[str, Any]] = []
    for ds_name in DATASETS:
        for seed in SEEDS:
            ds = load_dataset(ds_name, classes=tuple(range(10)), split=SPLIT, seed=seed, cache_dir=CACHE_DIR)
            lda_full = LinearDiscriminantAnalysis().fit(ds.X_train, ds.y_train)
            mlp_full = MLPClassifier(
                hidden_layer_sizes=(100,), max_iter=1000, early_stopping=True, random_state=seed
            ).fit(ds.X_train, ds.y_train)
            rows.append({
                "dataset": ds_name,
                "seed": seed,
                "method": "Full Pixels",
                "k": 784,
                "lda_val": float(lda_full.score(ds.X_val, ds.y_val)),
                "mlp_val": float(mlp_full.score(ds.X_val, ds.y_val)),
                "lda_test": float(lda_full.score(ds.X_test, ds.y_test)),
                "mlp_test": float(mlp_full.score(ds.X_test, ds.y_test)),
            })

            rng = np.random.default_rng(seed * 1000 + 17)
            for k in BUDGETS:
                lv, mv, lt, mt = [], [], [], []
                for draw in range(5):
                    idx = select_random_k(ds.n_features, k, rng)
                    X_tr, X_val, X_te = ds.X_train[:, idx], ds.X_val[:, idx], ds.X_test[:, idx]
                    lda = LinearDiscriminantAnalysis().fit(X_tr, ds.y_train)
                    mlp = MLPClassifier(
                        hidden_layer_sizes=(100,), max_iter=1000, early_stopping=True, random_state=seed + draw
                    ).fit(X_tr, ds.y_train)
                    lv.append(float(lda.score(X_val, ds.y_val)))
                    mv.append(float(mlp.score(X_val, ds.y_val)))
                    lt.append(float(lda.score(X_te, ds.y_test)))
                    mt.append(float(mlp.score(X_te, ds.y_test)))
                rows.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "method": "Random",
                    "k": k,
                    "lda_val": float(np.mean(lv)),
                    "mlp_val": float(np.mean(mv)),
                    "lda_test": float(np.mean(lt)),
                    "mlp_test": float(np.mean(mt)),
                })

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def build_fig1_common_ablations(best: dict[str, Any]) -> None:
    """Compact 1x4 validation ablation strip across MNIST and Fashion-MNIST."""
    rank_df = pd.read_csv(COMMON_DIR / "ablation_pca_rank_per_seed.csv")
    l1_df = pd.read_csv(COMMON_DIR / "ablation_l1_per_seed.csv")
    sp_df = pd.read_csv(COMMON_DIR / "ablation_spatial_per_seed.csv")
    cp_df = pd.read_csv(COMMON_DIR / "ablation_corr_per_seed.csv")

    base = rank_df[rank_df["pca_rank"] == best["pca_rank"]][["dataset", "seed", "k", "mean_val"]].rename(
        columns={"mean_val": "b_mean"}
    )
    ds_c = {"mnist": "#2563eb", "fashion_mnist": "#dc2626"}
    ds_lbl = {"mnist": "MNIST", "fashion_mnist": "Fashion"}

    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.25))

    # A: PCA Rank
    ax = axes[0]
    for ds_name in DATASETS:
        g = rank_df[rank_df["dataset"] == ds_name].groupby("pca_rank", as_index=False).mean(numeric_only=True)
        ax.plot(g["pca_rank"], 100 * g["lda_val"], color=ds_c[ds_name], marker="o", ls="--", lw=1.4, ms=4.5, label=f"{ds_lbl[ds_name]} LDA")
        ax.plot(g["pca_rank"], 100 * g["mlp_val"], color=ds_c[ds_name], marker="s", ls="-", lw=1.7, ms=4.5, label=f"{ds_lbl[ds_name]} MLP")
    ax.axvline(best["pca_rank"], color="#16a34a", ls=":", lw=1.6)
    ax.set_xticks([10, 20, 30, 40, 60])
    ax.set_ylim(69.8, 84.8)
    ax.set(xlabel="PCA Rank (r)", ylabel="Val Accuracy (%)", title="A. PCA Rank (r = 30)")
    ax.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper right")
    _clean_ax(ax)

    # B: L1 Penalty
    ax = axes[1]
    l1_m = l1_df.merge(base, on=["dataset", "seed", "k"])
    l1_m["delta"] = 100 * (l1_m["mean_val"] - l1_m["b_mean"])
    l1_vals = sorted(l1_m["l1_penalty"].unique())
    x_l1 = np.arange(len(l1_vals))
    for ds_name in DATASETS:
        g = l1_m[l1_m["dataset"] == ds_name].groupby("l1_penalty", as_index=False)["delta"].mean()
        ax.plot(x_l1, g["delta"], color=ds_c[ds_name], marker="o", lw=1.6, ms=4.5, label=ds_lbl[ds_name])
    comb = l1_m.groupby(["l1_penalty", "dataset"], as_index=False)["delta"].mean().groupby("l1_penalty", as_index=False)["delta"].mean()
    ax.plot(x_l1, comb["delta"], color="#111827", marker="D", ls="--", lw=1.8, ms=4.5, label="Avg")
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.1)
    ax.axvline(l1_vals.index(best["l1_penalty"]), color="#16a34a", ls=":", lw=1.6)
    ax.set_xticks(x_l1, [f"{v:g}" for v in l1_vals], fontsize=7.5, rotation=25)
    ax.set(xlabel=r"L1 Penalty ($\lambda_1$)", ylabel="Val Gain vs. SSPOC (% pts)", title=r"B. SSPOC + L1 ($\lambda_1 = 0.001$)")
    ax.legend(fontsize=7.2, frameon=False, loc="lower left")
    _clean_ax(ax)

    # C: Spatial Min-Dist (feasible only)
    ax = axes[2]
    feas = sp_df.groupby("d_min")["feasible"].mean()
    valid_d = [d for d in sorted(sp_df["d_min"].unique()) if feas[d] >= 1.0]
    sp_m = sp_df[sp_df["d_min"].isin(valid_d)].merge(base, on=["dataset", "seed", "k"])
    sp_m["delta"] = 100 * (sp_m["mean_val"] - sp_m["b_mean"])
    x_sp = np.arange(len(valid_d))
    for ds_name in DATASETS:
        g = sp_m[sp_m["dataset"] == ds_name].groupby("d_min", as_index=False)["delta"].mean()
        ax.plot(x_sp, g["delta"], color=ds_c[ds_name], marker="^", lw=1.6, ms=5.0, label=ds_lbl[ds_name])
    comb_sp = sp_m.groupby(["d_min", "dataset"], as_index=False)["delta"].mean().groupby("d_min", as_index=False)["delta"].mean()
    ax.plot(x_sp, comb_sp["delta"], color="#111827", marker="D", ls="--", lw=1.8, ms=4.5, label="Avg")
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.1)
    ax.axvline(valid_d.index(best["d_min"]), color="#16a34a", ls=":", lw=1.6)
    ax.set_xticks(x_sp, [f"{v:g}" for v in valid_d])
    ax.set(xlabel=r"Min Distance $d_{\min}$ (px)", ylabel="Val Gain (% pts)", title=r"C. Spatial Min-Dist ($d_{\min} = 1.2$)")
    ax.legend(fontsize=7.2, frameon=False, loc="upper center")
    _clean_ax(ax)

    # D: Corr-Pairwise heatmap
    ax = axes[3]
    cp_m = cp_df.merge(base, on=["dataset", "seed", "k"])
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
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            is_best = (float(piv.index[i]) == best["corr_lam"]) and (float(piv.columns[j]) == best["corr_beta"])
            ax.text(
                j, i, f"{mat[i, j]:+.1f}*" if is_best else f"{mat[i, j]:+.1f}",
                ha="center", va="center", fontsize=7.0,
                fontweight="bold" if is_best else "normal",
                color="white" if mat[i, j] < -3.5 else "black",
            )
    ax.set_xticks(range(len(piv.columns)), [f"{float(c):g}" for c in piv.columns], fontsize=7.5, rotation=25)
    ax.set_yticks(range(len(piv.index)), [f"{float(r):g}" for r in piv.index], fontsize=7.5)
    ax.set(xlabel=r"Penalty $\beta$", ylabel=r"Weight $\lambda$", title=r"D. Corr-Pairwise ($\Delta$ % pts)")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig1_common_ablations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_common_test_table(baselines_df: pd.DataFrame, best: dict[str, Any]) -> pd.DataFrame:
    """Combine 3-seed baselines and common-config methods into one tidy DataFrame."""
    base = pd.read_csv(COMMON_DIR / "ablation_pca_rank_per_seed.csv").query("pca_rank == @best['pca_rank']").assign(method="SSPOC")
    l1 = pd.read_csv(COMMON_DIR / "ablation_l1_per_seed.csv").query("l1_penalty == @best['l1_penalty']").assign(method="SSPOC + L1")
    sp = pd.read_csv(COMMON_DIR / "ablation_spatial_per_seed.csv").query("d_min == @best['d_min']").assign(method="Spatial Min-Dist")
    cp = pd.read_csv(COMMON_DIR / "ablation_corr_per_seed.csv").query(
        "lam == @best['corr_lam'] and beta == @best['corr_beta']"
    ).assign(method="Corr-Pairwise")
    cols = ["dataset", "seed", "method", "k", "lda_val", "mlp_val", "lda_test", "mlp_test"]
    return pd.concat([baselines_df[cols], base[cols], l1[cols], sp[cols], cp[cols]], ignore_index=True)


def build_fig3_sensor_maps(best: dict[str, Any]) -> None:
    """2x4 sensor placement maps at k=40 (seed=42, common config) for MNIST & Fashion-MNIST."""
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 4.9))
    row_titles = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}

    for r_idx, ds_name in enumerate(DATASETS):
        ds = load_dataset(ds_name, classes=tuple(range(10)), split=SPLIT, seed=42, cache_dir=CACHE_DIR)
        class_means = np.stack([ds.X_train[ds.y_train == c].mean(axis=0) for c in range(10)])
        bg = np.std(class_means, axis=0).reshape(28, 28)
        models = {
            "SSPOC": SSPOC(pca_rank=best["pca_rank"], n_sensors=40, seed=42),
            "SSPOC + L1": SSPOC(pca_rank=best["pca_rank"], n_sensors=40, l1_penalty=best["l1_penalty"], seed=42),
            "Spatial Min-Dist": SSPOC(
                pca_rank=best["pca_rank"], n_sensors=40, regularizer="spatial_min_dist",
                reg_params={"d_min": best["d_min"]}, image_shape=(28, 28), seed=42,
            ),
            "Corr-Pairwise": SSPOC(
                pca_rank=best["pca_rank"], n_sensors=40, regularizer="corr_pairwise",
                lam=best["corr_lam"], reg_params={"beta": best["corr_beta"], "n_restarts": 2}, seed=42,
            ),
        }
        for c_idx, (name, m) in enumerate(models.items()):
            m.fit(ds.X_train, ds.y_train)
            lda_acc = 100.0 * m.score(ds.X_test, ds.y_test)
            rr, cc = np.unravel_index(m.selected_sensors, (28, 28))
            ax = axes[r_idx, c_idx]
            ax.imshow(bg, cmap="gray")
            ax.scatter(cc, rr, facecolors="none", edgecolors="#ef4444", s=34, linewidths=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r_idx == 0:
                ax.set_title(f"{name}\n(LDA: {lda_acc:.1f}%)", fontsize=9.5, fontweight="bold")
            else:
                ax.set_title(f"(LDA: {lda_acc:.1f}%)", fontsize=9.0)
            if c_idx == 0:
                ax.set_ylabel(row_titles[ds_name], fontsize=10.0, fontweight="bold", labelpad=8)

    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    fig.savefig(FIG_DIR / "fig3_sensor_maps_k40.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig4_mnist_diagnostics() -> None:
    """Clear, intuitive 1x3 MNIST 5-seed diagnostics (Low-k Solve, Base-Score Bars, Over-Spreading)."""
    abl_a = pd.read_csv(ABL_DIR / "ablation_a_summary.csv")
    abl_e = pd.read_csv(ABL_DIR / "ablation_e_summary.csv")
    abl_d = pd.read_csv(ABL_DIR / "ablation_d_dmin_summary.csv")

    x = np.arange(len(BUDGETS), dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.7))

    # Panel A: Why sparse shared-support optimization matters at small k
    ax = axes[0]
    specs_a = [
        ("SSPOC_L21_Eq_L2Score", "SSPOC (shared support)", "#1e293b", "o", "-"),
        ("Entrywise_L1_Eq", "Independent L1 (no sharing)", "#d97706", "s", "--"),
        ("Direct_PsiW", r"No sparse solve ($\|\Psi W\|_2$)", "#dc2626", "D", ":"),
    ]
    vals_a: dict[str, np.ndarray] = {}
    for v, lbl, c, mk, ls in specs_a:
        g = abl_a[abl_a["variant"] == v].sort_values("k")
        y = 100.0 * g["lda_test_mean"].to_numpy()
        vals_a[v] = y
        ax.plot(x, y, color=c, marker=mk, ls=ls, lw=2.0, ms=5.5, label=lbl)
    # Highlight the big +10.0 pt gap at k=20 (x=1)
    y_top, y_bot = vals_a["SSPOC_L21_Eq_L2Score"][1], vals_a["Direct_PsiW"][1]
    ax.annotate(
        "", xy=(1.0, y_top - 0.5), xytext=(1.0, y_bot + 0.5),
        arrowprops={"arrowstyle": "<->", "color": "#475569", "lw": 1.3},
    )
    ax.text(
        1.14, 67.8, "+10.0 pts\nat k = 20", fontsize=7.5, color="#334155", fontweight="bold",
        va="center", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.2},
    )
    ax.set_xticks(x, [str(k) for k in BUDGETS])
    ax.set_ylim(47, 86)
    ax.set(xlabel="Sensor Budget (k)", ylabel="MNIST LDA Test Accuracy (%)", title="A. Sparse Solve Helps Most at Low k")
    ax.legend(fontsize=7.3, frameon=False, loc="lower right")
    _clean_ax(ax)

    # Panel B: Grouped bar chart comparing k=20 vs k=80 with d_min=2.0 spacing
    ax = axes[1]
    groups = [20, 80]
    bar_variants = [
        ("SSPOC_d0", "SSPOC (no spacing)", "#94a3b8"),
        ("SSPOC_d2", "SSPOC + spacing", "#2563eb"),
        ("Direct_PsiW_d2", r"Direct $\|\Psi W\|_2$ + spacing", "#7c3aed"),
        ("Pixel_Variance_d2", "Pixel Variance + spacing", "#16a34a"),
    ]
    gx = np.arange(len(groups), dtype=float)
    w = 0.19
    offsets = (-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w)
    for (v, lbl, col), off in zip(bar_variants, offsets):
        heights = [
            100.0 * float(abl_e[(abl_e["variant"] == v) & (abl_e["k"] == kv)]["lda_test_mean"].iloc[0])
            for kv in groups
        ]
        bars = ax.bar(gx + off, heights, width=w * 0.92, color=col, label=lbl, edgecolor="white", linewidth=0.6)
        for rect, h in zip(bars, heights):
            ax.text(
                rect.get_x() + rect.get_width() / 2, h + 0.45, f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.9, color="#1e293b", fontweight="bold",
            )
    ax.set_xticks(gx, ["Tight Budget\n(k = 20)", "Larger Budget\n(k = 80)"])
    ax.set_ylim(62, 91.5)
    ax.set(ylabel="MNIST LDA Test Accuracy (%)", title=r"B. Simple Scores + Spacing ($d_{\min}=2$) Catch Up")
    ax.legend(fontsize=7.0, frameon=False, ncol=2, loc="upper left")
    _clean_ax(ax)

    # Panel C: Single accuracy curve (LDA at k=80) + dead border pixels + infeasible region
    ax = axes[2]
    d_vals = [0.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    xd = np.arange(len(d_vals), dtype=float)
    g80 = abl_d[abl_d["k"] == 80].set_index("d_min")
    feas_x = xd[:5]
    lda_y = [100.0 * float(g80.loc[d, "lda_test_mean"]) for d in d_vals[:5]]
    dead_y = [float(g80.loc[d, "dead_pixels_mean"]) for d in d_vals[:5]]

    ax.axvspan(4.55, 5.45, color="#e2e8f0", alpha=0.75, zorder=0)
    ax.text(5.0, 81.2, "Infeasible\nat k = 80", ha="center", va="center", fontsize=7.6, color="#475569", fontweight="bold")
    l1 = ax.plot(feas_x, lda_y, color="#2563eb", marker="o", lw=2.1, ms=6.0, zorder=4, label="LDA Accuracy (%)")
    for idx_pt, (xi, yi) in enumerate(zip(feas_x, lda_y)):
        if idx_pt < 3:
            ax.text(xi, yi + 0.35, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#1d4ed8", fontweight="bold")
        elif idx_pt == 3:
            ax.text(xi - 0.14, yi - 0.25, f"{yi:.1f}%", ha="right", va="top", fontsize=7.0, color="#1d4ed8", fontweight="bold")
        else:
            ax.text(xi, yi - 0.38, f"{yi:.1f}%", ha="center", va="top", fontsize=7.0, color="#1d4ed8", fontweight="bold")
    ax.set_xticks(xd, [f"{v:g}" for v in d_vals])
    ax.set_xlim(-0.45, 5.45)
    ax.set_ylim(76.5, 85.6)
    ax.set(xlabel=r"Min Distance $d_{\min}$ (px)", ylabel="LDA Accuracy at k = 80 (%)", title="C. Too Much Spacing Spills into Border")
    _clean_ax(ax)

    ax2 = ax.twinx()
    b1 = ax2.bar(feas_x, dead_y, width=0.42, color="#dc2626", alpha=0.28, zorder=2, label="Empty Border Pixels")
    for xi, dy in zip(feas_x, dead_y):
        if dy > 0:
            ax2.text(xi, dy + 0.45, f"{dy:.1f}", ha="center", va="bottom", fontsize=7.0, color="#b91c1c", fontweight="bold")
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel("Empty Border Pixels (out of 80)", color="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")
    ax2.spines["top"].set_visible(False)

    lines = l1 + [b1]
    ax.legend(lines, [h.get_label() for h in lines], fontsize=7.3, frameon=False, loc="lower left")

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig4_mnist_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig5_corruption_examples() -> None:
    """Visual 1x6 strip showing a test MNIST digit under each corruption with 40 SSPOC sensors."""
    ds = load_dataset("mnist", classes=tuple(range(10)), split=SPLIT, seed=42, cache_dir=CACHE_DIR)
    model = SSPOC(pca_rank=20, n_sensors=40, seed=42).fit(ds.X_train, ds.y_train)
    sensors = model.selected_sensors
    rr, cc = np.unravel_index(sensors, (28, 28))

    # Pick a crisp, clean digit '3' from the test set
    three_idx = int(np.where(ds.y_test == 3)[0][1])
    clean_vec = ds.X_test[three_idx : three_idx + 1]
    clean_img = clean_vec.reshape(28, 28)

    rng_noise = np.random.default_rng(7)
    noisy_img = np.clip(add_gaussian_noise(clean_vec, sigma=0.35, rng=rng_noise), 0.0, 1.0).reshape(28, 28)

    rng_drop = np.random.default_rng(11)
    drop_mask = rng_drop.random(len(sensors)) < 0.50

    occ_img = clean_img.copy()
    r0, c0, psize = 8, 9, 12
    occ_img[r0 : r0 + psize, c0 : c0 + psize] = 0.0

    shift_img = nd_shift(clean_img, shift=(2.5, 2.5), order=1, mode="constant", cval=0.0)
    rot_img = nd_rotate(clean_img, angle=30.0, reshape=False, order=1, mode="constant", cval=0.0)

    panels = [
        ("Clean Image", clean_img, "normal"),
        (r"Gaussian Noise ($\sigma=0.35$)", noisy_img, "normal"),
        ("Sensor Dropout (50%)", clean_img, "dropout"),
        (r"Patch Occlusion ($12\times 12$)", occ_img, "occlusion"),
        ("Translation Shift (3 px)", shift_img, "normal"),
        (r"Rotation ($30^\circ$)", rot_img, "normal"),
    ]

    fig, axes = plt.subplots(1, 6, figsize=(13.2, 2.65))
    for ax, (title, img, mode) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        if mode == "dropout":
            ax.scatter(cc[~drop_mask], rr[~drop_mask], facecolors="none", edgecolors="#ef4444", s=34, linewidths=1.2)
            ax.scatter(cc[drop_mask], rr[drop_mask], marker="x", color="#38bdf8", s=30, linewidths=1.3)
        else:
            ax.scatter(cc, rr, facecolors="none", edgecolors="#ef4444", s=34, linewidths=1.2)
            if mode == "occlusion":
                rect = plt.Rectangle(
                    (c0 - 0.5, r0 - 0.5), psize, psize,
                    fill=False, edgecolor="#f59e0b", linestyle="--", linewidth=1.6,
                )
                ax.add_patch(rect)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    # Shared compact legend below strip
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#ef4444", markeredgewidth=1.3, markersize=6.5, label="Active SSPOC sensor (k = 40)"),
        plt.Line2D([0], [0], marker="x", color="w", markeredgecolor="#38bdf8", markeredgewidth=1.4, markersize=6.5, label="Dropped sensor (50%)"),
        plt.Line2D([0], [0], color="#f59e0b", linestyle="--", linewidth=1.6, label=r"Occluded $12\times 12$ patch"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.5)
    fig.savefig(FIG_DIR / "fig5_corruption_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_report_tables(df: pd.DataFrame) -> None:
    """Print exact cross-dataset summary numbers for LaTeX tables."""
    print("\n=== TABLE 1 DATA: 3-SEED HELD-OUT TEST ACCURACY (mean +/- std %) ===")
    for ds_name in DATASETS:
        print(f"\n--- {ds_name.upper()} ---")
        sub = df[df["dataset"] == ds_name]
        for m in ("Full Pixels", "Random", "SSPOC", "SSPOC + L1", "Spatial Min-Dist", "Corr-Pairwise"):
            gm = sub[sub["method"] == m]
            if m == "Full Pixels":
                print(
                    f"  {m:16s} | k=784 | LDA: {100*gm['lda_test'].mean():.1f}+/-{100*gm['lda_test'].std():.1f} "
                    f"| MLP: {100*gm['mlp_test'].mean():.1f}+/-{100*gm['mlp_test'].std():.1f}"
                )
            else:
                parts_l = []
                parts_m = []
                for k in BUDGETS:
                    gk = gm[gm["k"] == k]
                    parts_l.append(f"k={k}: {100*gk['lda_test'].mean():.1f}+/-{100*gk['lda_test'].std():.1f}")
                    parts_m.append(f"k={k}: {100*gk['mlp_test'].mean():.1f}+/-{100*gk['mlp_test'].std():.1f}")
                print(f"  {m:16s} | LDA | " + "  ".join(parts_l))
                print(f"  {'':16s} | MLP | " + "  ".join(parts_m))

    print("\n=== PAIRED TEST DELTAS VS SSPOC (3-seed mean % pts, across k=10..80) ===")
    base = df[df["method"] == "SSPOC"][["dataset", "seed", "k", "lda_test", "mlp_test"]].rename(
        columns={"lda_test": "b_l", "mlp_test": "b_m"}
    )
    m_df = df[df["method"].isin(["SSPOC + L1", "Spatial Min-Dist", "Corr-Pairwise"])].merge(base, on=["dataset", "seed", "k"])
    m_df["dl"] = 100 * (m_df["lda_test"] - m_df["b_l"])
    m_df["dm"] = 100 * (m_df["mlp_test"] - m_df["b_m"])
    m_df["da"] = 0.5 * (m_df["dl"] + m_df["dm"])
    print(m_df.groupby(["dataset", "method"])[["dl", "dm", "da"]].mean().round(2).to_string())
    print("\nCombined:")
    print(m_df.groupby("method")[["dl", "dm", "da"]].mean().round(2).to_string())

    if ROB_CSV.exists():
        print("\n=== TABLE 2 DATA: 5-SEED MNIST k=40 ROBUSTNESS AT MAX SEVERITY (mean +/- std %) ===")
        rob = pd.read_csv(ROB_CSV)
        corrs = [
            ("gaussian_noise", 0.35),
            ("sensor_dropout", 0.5),
            ("patch_occlusion", 12.0),
            ("translation", 3.0),
            ("rotation", 30.0),
        ]
        for method in ("full", "random", "sspoc", "sspoc_l1", "spatial_min_dist", "corr_pairwise"):
            clean_r = rob[(rob["method"] == method) & (rob["corruption"] == "gaussian_noise") & (rob["severity"] == 0.0)].iloc[0]
            parts = [f"Clean: {100*clean_r['corrupted_accuracy_mean']:.1f}+/-{100*clean_r['corrupted_accuracy_std']:.1f}"]
            for cname, sev in corrs:
                r = rob[(rob["method"] == method) & (rob["corruption"] == cname) & (rob["severity"] == sev)].iloc[0]
                parts.append(f"{cname[:5]}: {100*r['corrupted_accuracy_mean']:.1f}+/-{100*r['corrupted_accuracy_std']:.1f}")
            print(f"  {method:16s} | " + " | ".join(parts))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    best = json.loads((COMMON_DIR / "best_common_config.json").read_text(encoding="utf-8"))
    baselines_df = compute_cross_dataset_baselines(COMMON_DIR / "cross_dataset_baselines.csv")
    full_df = load_common_test_table(baselines_df, best)

    build_fig1_common_ablations(best)
    build_fig3_sensor_maps(best)
    build_fig4_mnist_diagnostics()
    build_fig5_corruption_examples()
    print_report_tables(full_df)
    print(f"\nAll 4 report figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
