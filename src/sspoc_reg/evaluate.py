"""Unified experiment evaluation harness for baseline and regularized SSPOC."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sspoc_reg.classifiers import DownstreamModel, fit_downstream_classifier
from sspoc_reg.lda import LDAResult, fit_lda
from sspoc_reg.pca import PCABasis, fit_pca, project
from sspoc_reg.regularizers import (
    compute_train_correlation_matrix,
    select_min_distance_greedy,
    solve_redundancy_pairwise_sspoc,
)
from sspoc_reg.selection import SelectionResult, select_random_k, select_top_k
from sspoc_reg.sspoc import SSPOCSolution, solve_sspoc
from sspoc_reg.utils.config import ExperimentConfig, save_resolved_config
from sspoc_reg.utils.corruptions import (
    add_gaussian_noise,
    apply_patch_occlusion,
    apply_rotation,
    apply_sensor_dropout,
    apply_translation,
)
from sspoc_reg.utils.data import DatasetSplit, index_to_coords, load_dataset
from sspoc_reg.utils.metrics import (
    compute_classification_metrics,
    compute_heldout_redundancy,
    compute_spatial_metrics,
)
from sspoc_reg.utils.plotting import plot_accuracy_vs_budget, plot_robustness_curves

_NAN = float("nan")
_AGG_COLS = (
    "train_accuracy", "val_accuracy", "val_balanced_accuracy", "test_accuracy", "test_balanced_accuracy",
    "fidelity_pre", "fidelity_truncated", "fidelity_refit", "support_size_raw", "selection_time_sec",
    "spatial_min_dist", "spatial_mean_dist", "redundancy_mean_abs_corr",
)
_RAND_KEYS = (
    "train_accuracy", "val_accuracy", "val_balanced_accuracy", "test_accuracy", "test_balanced_accuracy",
    "classifier_fit_time_sec", "spatial_min_dist", "spatial_mean_dist", "spatial_max_dist",
    "redundancy_mean_abs_corr", "redundancy_max_abs_corr", "n_zero_var_selected",
)
_DEFAULT_CORRUPTIONS: dict[str, list[float]] = {
    "gaussian_noise": [0.0, 0.1, 0.2, 0.35], "sensor_dropout": [0.0, 0.1, 0.25, 0.5],
    "patch_occlusion": [0, 4, 8, 12], "translation": [0.0, 1.0, 2.0, 3.0], "rotation": [0.0, 10.0, 20.0, 30.0],
}


@dataclass
class SeedContext:
    """Cached training-only artifacts for one seed to avoid redundant solves."""

    dataset: DatasetSplit
    basis: PCABasis
    lda_res: LDAResult
    seed: int
    sspoc_cache: dict[tuple[Any, ...], SSPOCSolution]
    corr_matrix: np.ndarray | None = None

    @property
    def target_w(self) -> np.ndarray:
        return self.lda_res.w if self.dataset.n_classes == 2 else self.lda_res.W

    def get_base_sspoc(
        self, formulation: str = "equality_l1", lam: float = 1e-3, l1_penalty: float = 0.0
    ) -> SSPOCSolution:
        if formulation in {"equality", "equality_l1"}:
            mode = "equality"
        elif formulation in {"relaxed", "relaxed_l1"}:
            mode = "relaxed"
        else:
            raise ValueError(f"Unknown formulation={formulation!r}")
        key = ("base", mode, None if mode == "equality" else float(lam), float(l1_penalty))
        if key not in self.sspoc_cache:
            self.sspoc_cache[key] = solve_sspoc(
                self.basis.Psi, self.target_w, mode=mode, lam=lam, l1_penalty=l1_penalty
            )
        return self.sspoc_cache[key]

    def get_corr_matrix(self) -> np.ndarray:
        if self.corr_matrix is None:
            self.corr_matrix, _ = compute_train_correlation_matrix(self.dataset.X_train)
        return self.corr_matrix


def _evaluate_subset(
    dataset: DatasetSplit, indices: np.ndarray, classifier_name: str, seed: int
) -> tuple[dict[str, Any], DownstreamModel]:
    X_tr, X_val, X_te = dataset.X_train[:, indices], dataset.X_val[:, indices], dataset.X_test[:, indices]
    model = fit_downstream_classifier(classifier_name, X_tr, dataset.y_train, seed=seed)
    tr_m = compute_classification_metrics(dataset.y_train, model.predict(X_tr))
    val_m = compute_classification_metrics(dataset.y_val, model.predict(X_val))
    te_m = compute_classification_metrics(dataset.y_test, model.predict(X_te))
    return {
        "train_accuracy": tr_m["accuracy"], "val_accuracy": val_m["accuracy"],
        "val_balanced_accuracy": val_m["balanced_accuracy"], "test_accuracy": te_m["accuracy"],
        "test_balanced_accuracy": te_m["balanced_accuracy"],
        "classifier_fit_time_sec": model.fit_time_sec, "classifier_is_degenerate": model.is_degenerate,
    }, model


def _base_row(
    seed: int, method: str, method_class: str, config: ExperimentConfig, k: int, **overrides: Any
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "seed": seed, "method": method, "method_class": method_class,
        "classifier": config.classifier, "pca_rank": config.pca_rank, "k": int(k),
        "selected_param": "", "solver_name": "", "solver_status": "", "selection_time_sec": 0.0,
        "fidelity_pre": _NAN, "fidelity_truncated": _NAN, "fidelity_refit": _NAN,
        "support_size_raw": int(k), "support_rank": _NAN,
        "spatial_min_dist": _NAN, "spatial_mean_dist": _NAN, "spatial_max_dist": _NAN,
        "redundancy_mean_abs_corr": _NAN, "redundancy_max_abs_corr": _NAN, "n_zero_var_selected": 0,
    }
    row.update(overrides)
    return row


def _build_method_row(
    seed: int, method_name: str, config: ExperimentConfig, k: int,
    sel: SelectionResult, sol: SSPOCSolution, ev: dict[str, Any], ds: DatasetSplit, selected_param: str = "",
) -> dict[str, Any]:
    return _base_row(
        seed, method_name, sel.method_class, config, k,
        selected_param=selected_param, solver_name=sol.solver_name, solver_status=sol.status,
        selection_time_sec=float(sol.solve_time_sec), fidelity_pre=sel.fidelity_pre,
        fidelity_truncated=sel.fidelity_truncated,
        fidelity_refit=sel.fidelity_refit if sel.fidelity_refit is not None else _NAN,
        support_size_raw=sel.support_size_raw, support_rank=sel.support_rank, **ev,
        **compute_spatial_metrics(sel.indices, ds.image_shape),
        **compute_heldout_redundancy(ds.X_test, sel.indices),
    )


def _pick_best_val(
    ctx: SeedContext, config: ExperimentConfig, name: str, k: int, param_name: str,
    param_grid: Sequence[float],
    build_candidate: Callable[[float], tuple[SSPOCSolution, SelectionResult]],
    format_param: Callable[[float], str],
    allow_infeasible: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], SelectionResult, DownstreamModel]:
    """Sweep a hyperparameter grid using validation accuracy only (zero test leakage)."""
    sweep_rows: list[dict[str, Any]] = []
    best_score: tuple[float, float, float] | None = None
    best_bundle: tuple[dict[str, Any], SelectionResult, DownstreamModel] | None = None

    for val in param_grid:
        try:
            sol, sel = build_candidate(val)
        except ValueError as err:
            if not allow_infeasible:
                raise
            sweep_rows.append({
                "seed": ctx.seed, "method": name, "k": k, "param_name": param_name, "param_value": val,
                "status": "infeasible", "error": str(err), "val_accuracy": _NAN, "test_accuracy": _NAN,
                "fidelity_refit": _NAN, "spatial_min_dist": _NAN, "redundancy_mean_abs_corr": _NAN,
            })
            continue
        ev, clf = _evaluate_subset(ctx.dataset, sel.indices, config.classifier, seed=ctx.seed)
        row = _build_method_row(ctx.seed, name, config, k, sel, sol, ev, ctx.dataset, format_param(val))
        sweep_rows.append({
            "seed": ctx.seed, "method": name, "k": k, "param_name": param_name, "param_value": val,
            "status": "ok", "error": "", "val_accuracy": row["val_accuracy"], "test_accuracy": row["test_accuracy"],
            "fidelity_refit": row["fidelity_refit"], "spatial_min_dist": row["spatial_min_dist"],
            "redundancy_mean_abs_corr": row["redundancy_mean_abs_corr"],
        })
        fid = row["fidelity_refit"] if np.isfinite(row["fidelity_refit"]) else float("inf")
        score = (round(row["val_accuracy"], 12), -float(val), -fid)
        if best_score is None or score > best_score:
            best_score, best_bundle = score, (row, sel, clf)

    if best_bundle is None:
        raise RuntimeError(f"All {param_name} values infeasible for {name} at k={k}")
    return best_bundle[0], sweep_rows, best_bundle[1], best_bundle[2]


def _evaluate_method_spec(
    ctx: SeedContext, config: ExperimentConfig, method_spec: dict[str, Any], k: int
) -> tuple[dict[str, Any], list[dict[str, Any]], SelectionResult, DownstreamModel]:
    """Run one non-full, non-random method at budget k with validation-only HP selection."""
    kind, name, ds = str(method_spec["kind"]), str(method_spec["name"]), ctx.dataset
    refit, thresh, lam_def = config.selection.refit_on_support, config.selection.support_threshold, config.selection.relaxed_lambda

    if kind == "sspoc":
        form = str(method_spec.get("formulation", config.selection.baseline_solver))
        sol = ctx.get_base_sspoc(form, float(method_spec.get("lam", lam_def)), float(method_spec.get("l1_penalty", 0.0)))
        sel = select_top_k(sol.weights, k, ctx.basis.Psi, ctx.target_w, refit, thresh, f"convex_{sol.formulation}_top_k")
        ev, clf = _evaluate_subset(ds, sel.indices, config.classifier, seed=ctx.seed)
        return _build_method_row(ctx.seed, name, config, k, sel, sol, ev, ds), [], sel, clf

    if kind == "sspoc_l1":
        form, lam = str(method_spec.get("formulation", "equality_l1")), float(method_spec.get("lam", lam_def))
        grid = [float(v) for v in method_spec.get("l1_penalty_grid", [0.0, 0.001, 0.01, 0.1])]

        def _cand_l1(v: float) -> tuple[SSPOCSolution, SelectionResult]:
            sol = ctx.get_base_sspoc(form, lam, l1_penalty=v)
            return sol, select_top_k(sol.weights, k, ctx.basis.Psi, ctx.target_w, refit, thresh, "convex_sspoc_l21_l1_top_k")

        return _pick_best_val(ctx, config, name, k, "l1_penalty", grid, _cand_l1, lambda v: f"l1_penalty={v}")

    if kind == "spatial_min_dist":
        sol = ctx.get_base_sspoc(str(method_spec.get("base_formulation", "equality_l1")), float(method_spec.get("lam", lam_def)))
        metric, grid = str(method_spec.get("metric", "euclidean")), [float(d) for d in method_spec.get("d_min_grid", [0.0, 2.0])]
        return _pick_best_val(
            ctx, config, name, k, "d_min", grid,
            lambda d: (sol, select_min_distance_greedy(sol.weights, k, ds.image_shape, d, ctx.basis.Psi, ctx.target_w, refit, thresh, metric)),
            lambda d: f"d_min={d}", allow_infeasible=True,
        )

    if kind == "corr_pairwise":
        lam, n_restarts = float(method_spec.get("lam", lam_def)), int(method_spec.get("n_restarts", 3))
        C_tr, grid = ctx.get_corr_matrix(), [float(b) for b in method_spec.get("beta_grid", [0.05])]
        warm = ctx.get_base_sspoc("relaxed", lam=lam).weights

        def _cand_cp(b: float) -> tuple[SSPOCSolution, SelectionResult]:
            c_key = ("corr_pairwise", lam, b, n_restarts)
            if c_key not in ctx.sspoc_cache:
                ctx.sspoc_cache[c_key] = solve_redundancy_pairwise_sspoc(
                    ctx.basis.Psi, ctx.target_w, C_tr, lam=lam, beta=b, n_restarts=n_restarts, seed=ctx.seed, warm_start=warm
                )
            sol = ctx.sspoc_cache[c_key]
            return sol, select_top_k(sol.weights, k, ctx.basis.Psi, ctx.target_w, refit, thresh, "nonconvex_redundancy_pairwise_lbfgs")

        return _pick_best_val(ctx, config, name, k, "beta", grid, _cand_cp, lambda b: f"beta={b}")

    raise ValueError(f"Unknown method kind={kind!r} in config.methods")


def _default_methods(config: ExperimentConfig) -> list[dict[str, Any]]:
    return [
        {"name": "full", "kind": "full"},
        {"name": "random", "kind": "random"},
        {"name": "sspoc", "kind": "sspoc", "formulation": config.selection.baseline_solver, "lam": config.selection.relaxed_lambda},
    ]


def _make_seed_context(config: ExperimentConfig, seed: int) -> SeedContext:
    ds = load_dataset(
        config.dataset, config.classes, config.split.as_tuple(), seed,
        config.scale_unit, config.max_samples, config.data_cache_dir,
    )
    basis = fit_pca(ds.X_train, rank=config.pca_rank)
    lda_res = fit_lda(project(ds.X_train, basis), ds.y_train, shrinkage=config.selection.lda_shrinkage, cross_check_sklearn=True)
    return SeedContext(dataset=ds, basis=basis, lda_res=lda_res, seed=seed, sspoc_cache={})


def run_single_seed_baseline(
    config: ExperimentConfig, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run all configured methods for one random seed."""
    ctx = _make_seed_context(config, seed)
    ds, basis, lda_res, n = ctx.dataset, ctx.basis, ctx.lda_res, ctx.dataset.n_features
    methods_cfg = list(config.methods) if config.methods else _default_methods(config)
    base_sol = ctx.get_base_sspoc(config.selection.baseline_solver, config.selection.relaxed_lambda)

    rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    seed_detail: dict[str, Any] = {
        "seed": seed, "dataset": ds.dataset_name, "classes": list(ds.class_names),
        "n_train": int(ds.X_train.shape[0]), "n_val": int(ds.X_val.shape[0]), "n_test": int(ds.X_test.shape[0]),
        "n_features": n, "image_shape": list(ds.image_shape),
        "pca": {"rank": basis.rank, "effective_rank": basis.effective_rank, "cumulative_explained_variance": float(np.sum(basis.explained_variance_ratio))},
        "lda": {"n_discriminants": lda_res.n_components, "shrinkage": lda_res.shrinkage, "within_scatter_cond": lda_res.within_scatter_cond, "sklearn_cosine_similarity": lda_res.sklearn_cosine_similarity},
        "sspoc_solver": {"formulation": base_sol.formulation, "solver_name": base_sol.solver_name, "status": base_sol.status, "solve_time_sec": base_sol.solve_time_sec, "fidelity_residual": base_sol.fidelity_residual},
        "methods": {},
    }

    full_spec = next((m for m in methods_cfg if m["kind"] == "full"), None)
    if full_spec is not None:
        full_name = str(full_spec.get("name", "full"))
        full_eval, _ = _evaluate_subset(ds, np.arange(n, dtype=np.int64), config.classifier, seed=seed)
        rows.append(_base_row(seed, full_name, "full_measurement", config, n, support_rank=min(n, config.pca_rank), **full_eval))
        seed_detail["methods"][full_name] = full_eval

    rng_rand = np.random.default_rng(seed * 1000 + 17)
    rand_spec = next((m for m in methods_cfg if m["kind"] == "random"), None)
    non_full = [m for m in methods_cfg if m["kind"] not in {"full", "random"}]

    for k in config.sensor_budgets:
        if k > n:
            raise ValueError(f"Budget k={k} exceeds n_features={n}")
        if rand_spec is not None:
            rand_name = str(rand_spec.get("name", "random"))
            draws = [
                {**_evaluate_subset(ds, r_idx, config.classifier, seed + d_idx)[0],
                 **compute_spatial_metrics(r_idx, ds.image_shape),
                 **compute_heldout_redundancy(ds.X_test, r_idx)}
                for d_idx in range(config.n_random_draws)
                for r_idx in [select_random_k(n, k, rng_rand)]
            ]
            rows.append(_base_row(
                seed, rand_name, "random_baseline", config, k, solver_name="rng.choice", solver_status="ok",
                **{key: float(np.nanmean([float(r[key]) for r in draws])) for key in _RAND_KEYS},
                classifier_is_degenerate=any(r["classifier_is_degenerate"] for r in draws),
            ))
        for m_spec in non_full:
            row, m_sweep, sel, _ = _evaluate_method_spec(ctx, config, m_spec, k=k)
            rows.append(row)
            sweep_rows.extend(m_sweep)
            seed_detail["methods"].setdefault(str(m_spec["name"]), {})[str(k)] = {
                "selected_indices": sel.indices.tolist(), "selected_coords_rc": index_to_coords(sel.indices, ds.image_shape).tolist(),
                "selected_param": row["selected_param"], "val_accuracy": row["val_accuracy"],
                "test_accuracy": row["test_accuracy"], "fidelity_refit": row["fidelity_refit"],
                "spatial_min_dist": row["spatial_min_dist"], "redundancy_mean_abs_corr": row["redundancy_mean_abs_corr"],
            }
    return rows, seed_detail, sweep_rows


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed results into mean and std per (method, method_class, classifier, pca_rank, k)."""
    present = [c for c in _AGG_COLS if c in df.columns]
    agg_records: list[dict[str, Any]] = []
    for (method, method_class, classifier, pca_rank, k), grp in df.groupby(
        ["method", "method_class", "classifier", "pca_rank", "k"], sort=False
    ):
        rec: dict[str, Any] = {
            "method": method, "method_class": method_class, "classifier": classifier,
            "pca_rank": int(pca_rank), "k": int(k), "n_seeds": int(grp["seed"].nunique()),
        }
        for col in present:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            rec[f"{col}_mean"] = float(np.mean(vals)) if vals.size > 0 else _NAN
            rec[f"{col}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        agg_records.append(rec)
    return pd.DataFrame(agg_records)


def run_experiment(config: ExperimentConfig, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run full multi-seed experiment, persist configs/CSVs/JSON/plot, and return summary."""
    out_dir = Path(output_dir or config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, out_dir / "resolved_config.yaml")

    all_rows, all_sweeps, seed_details = [], [], []
    for seed in config.seeds:
        rows, detail, sweeps = run_single_seed_baseline(config, seed=seed)
        all_rows.extend(rows)
        all_sweeps.extend(sweeps)
        seed_details.append(detail)

    df = pd.DataFrame(all_rows)
    agg_df = aggregate_results(df)
    df.to_csv(out_dir / "results_summary.csv", index=False)
    agg_df.to_csv(out_dir / "results_aggregated.csv", index=False)
    if all_sweeps:
        pd.DataFrame(all_sweeps).to_csv(out_dir / "sweep_results.csv", index=False)

    with (out_dir / "results_detailed.json").open("w", encoding="utf-8") as f:
        json.dump({"config": config.to_dict(), "seeds": seed_details}, f, indent=2)

    n_cls = len(config.classes) if config.classes else "all"
    plot_accuracy_vs_budget(
        agg_df, out_dir / "plots" / "accuracy_vs_k.png",
        title=f"{config.name}: {config.dataset} ({n_cls} classes, r={config.pca_rank}, {len(config.seeds)} seed(s))",
    )
    return {"output_dir": str(out_dir), "summary_df": df, "aggregated_df": agg_df}


def _apply_image_corruption(
    corr_name: str, X_test: np.ndarray, image_shape: tuple[int, int], sev: float, rng: np.random.Generator
) -> np.ndarray:
    if corr_name == "gaussian_noise":
        return add_gaussian_noise(X_test, float(sev), rng)
    if corr_name == "patch_occlusion":
        return apply_patch_occlusion(X_test, image_shape, int(sev), rng)
    if corr_name == "translation":
        return apply_translation(X_test, image_shape, float(sev), rng)
    if corr_name == "rotation":
        return apply_rotation(X_test, image_shape, float(sev), rng)
    raise ValueError(f"Unknown corruption={corr_name!r}")


def run_robustness_benchmark(config: ExperimentConfig, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run robustness and distribution-shift evaluation across seeds and severities."""
    out_dir = Path(output_dir or config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, out_dir / "resolved_config.yaml")

    rob_cfg = config.robustness
    k, n_mc = int(rob_cfg.get("k", config.sensor_budgets[0])), int(rob_cfg.get("n_mc_trials", 3))
    corruptions_spec: dict[str, list[float]] = dict(rob_cfg.get("corruptions", _DEFAULT_CORRUPTIONS))
    methods_cfg = list(config.methods) if config.methods else _default_methods(config)

    records: list[dict[str, Any]] = []
    for seed in config.seeds:
        ctx = _make_seed_context(config, seed)
        ds, basis, n = ctx.dataset, ctx.basis, ctx.dataset.n_features
        all_idx, rng_rand = np.arange(n, dtype=np.int64), np.random.default_rng(seed * 1000 + 91)

        fitted: list[tuple[str, np.ndarray, DownstreamModel, float]] = []
        for m_spec in methods_cfg:
            m_name, m_kind = str(m_spec["name"]), str(m_spec["kind"])
            if m_kind in {"full", "random"}:
                idx = all_idx if m_kind == "full" else select_random_k(n, k, rng_rand)
                ev, clf = _evaluate_subset(ds, idx, config.classifier, seed=seed)
                fitted.append((m_name, idx, clf, float(ev["test_accuracy"])))
            else:
                row, _, sel, clf = _evaluate_method_spec(ctx, config, m_spec, k=k)
                fitted.append((m_name, sel.indices, clf, float(row["test_accuracy"])))

        for corr_name, severities in corruptions_spec.items():
            for sev in severities:
                t_seeds = [seed * 10000 + round(float(sev) * 1000) + t for t in range(1 if float(sev) == 0.0 else n_mc)]
                corrupted = None if corr_name == "sensor_dropout" else [
                    _apply_image_corruption(corr_name, ds.X_test, ds.image_shape, sev, np.random.default_rng(ts))
                    for ts in t_seeds
                ]
                for m_name, idx, clf, clean_acc in fitted:
                    accs = [
                        compute_classification_metrics(
                            ds.y_test,
                            clf.predict(
                                apply_sensor_dropout(ds.X_test[:, idx], float(sev), basis.mean[idx], np.random.default_rng(ts))
                                if corrupted is None else corrupted[t_idx][:, idx]
                            ),
                        )["accuracy"]
                        for t_idx, ts in enumerate(t_seeds)
                    ]
                    mean_corr = float(np.mean(accs))
                    records.append({
                        "seed": seed, "method": m_name, "k": len(idx), "corruption": corr_name,
                        "severity": float(sev), "clean_accuracy": clean_acc,
                        "corrupted_accuracy": mean_corr, "delta_accuracy": mean_corr - clean_acc,
                    })

    df = pd.DataFrame(records)
    agg_df = pd.DataFrame([
        {
            "method": method, "k": int(k_val), "corruption": corr, "severity": float(sev),
            "n_seeds": int(grp["seed"].nunique()), "clean_accuracy_mean": float(np.mean(grp["clean_accuracy"])),
            "corrupted_accuracy_mean": float(np.mean(c_accs)),
            "corrupted_accuracy_std": float(np.std(c_accs, ddof=1)) if c_accs.size > 1 else 0.0,
            "delta_accuracy_mean": float(np.mean(d_accs)),
            "delta_accuracy_std": float(np.std(d_accs, ddof=1)) if d_accs.size > 1 else 0.0,
        }
        for (method, k_val, corr, sev), grp in df.groupby(["method", "k", "corruption", "severity"], sort=False)
        for c_accs, d_accs in [(grp["corrupted_accuracy"].to_numpy(float), grp["delta_accuracy"].to_numpy(float))]
    ])

    df.to_csv(out_dir / "robustness_summary.csv", index=False)
    agg_df.to_csv(out_dir / "robustness_aggregated.csv", index=False)
    plot_robustness_curves(
        agg_df, out_dir / "plots" / "robustness_curves.png",
        title=f"{config.name}: {config.dataset} Robustness (k={k}, {len(config.seeds)} seeds)",
    )
    return {"output_dir": str(out_dir), "summary_df": df, "aggregated_df": agg_df}
