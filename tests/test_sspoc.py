"""Unit tests for SSPOC solvers, top-k refit, classifiers, pipeline, and SSPOC estimator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sspoc_reg import SSPOC
from sspoc_reg.classifiers import fit_downstream_classifier
from sspoc_reg.evaluate import run_experiment
from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import fit_pca, project
from sspoc_reg.selection import (
    select_top_k,
    sensor_importance_scores,
    validate_sensor_indices,
)
from sspoc_reg.sspoc import solve_sspoc
from sspoc_reg.utils.config import ExperimentConfig, SelectionConfig, SplitConfig
from sspoc_reg.utils.data import load_sklearn_digits


def test_exact_4sensor_and_1d_sspoc_solvers() -> None:
    Psi = np.array([[0.8, 0.0], [0.6, 0.0], [0.0, 0.6], [0.0, 0.8]], dtype=np.float64)
    sol = solve_sspoc(Psi, np.array([1.0, -1.0]), mode="equality")
    assert sol.status in ("optimal", "optimal_inaccurate") and sol.fidelity_residual < 1e-10
    assert np.allclose(sol.weights, [1.25, 0.0, 0.0, -1.25], atol=1e-6)

    ds = load_sklearn_digits(classes=(0, 1), seed=42)
    basis = fit_pca(ds.X_train, rank=10)
    w = fit_lda(project(ds.X_train, basis), ds.y_train).w
    eq = solve_sspoc(basis.Psi, w, mode="equality")
    assert eq.status in ("optimal", "optimal_inaccurate") and eq.fidelity_residual < 1e-6

    r_sm, r_md, r_lg = [solve_sspoc(basis.Psi, w, mode="relaxed", lam=v) for v in (1e-5, 5e-2, 0.5)]
    assert r_sm.fidelity_residual < r_md.fidelity_residual < r_lg.fidelity_residual
    assert np.linalg.norm(r_sm.weights, 1) > np.linalg.norm(r_md.weights, 1) > np.linalg.norm(r_lg.weights, 1)


def test_2d_multiclass_sspoc_and_l1_penalty_monotonicity() -> None:
    ds = load_sklearn_digits(classes=(0, 1, 2, 3), seed=42)
    basis = fit_pca(ds.X_train, rank=12)
    W = fit_lda(project(ds.X_train, basis), ds.y_train, shrinkage=1e-4).W

    sol_eq = solve_sspoc(basis.Psi, W, mode="equality")
    assert sol_eq.status in ("optimal", "optimal_inaccurate") and sol_eq.weights.shape == (64, 3)
    assert sol_eq.fidelity_residual < 1e-5 and int(np.sum(np.linalg.norm(sol_eq.weights, axis=1) > 1e-4)) <= 45
    assert solve_sspoc(basis.Psi, W, mode="relaxed", lam=1e-3).fidelity_residual < 0.05

    s0, sm, sh = [solve_sspoc(basis.Psi, W, mode="equality", l1_penalty=p) for p in (0.0, 0.1, 1.0)]
    assert np.allclose(s0.weights, sol_eq.weights, atol=1e-5) and sm.fidelity_residual < 1e-5
    assert sh.metadata["entry_l1_norm"] <= sm.metadata["entry_l1_norm"] + 1e-5 <= s0.metadata["entry_l1_norm"] + 2e-5
    assert sh.metadata["entry_l1_norm"] < s0.metadata["entry_l1_norm"]
    sel4 = select_top_k(sol_eq.weights, k=6, Psi=basis.Psi, w=W, refit=True)
    assert sel4.weights_refit is not None and sel4.weights_refit.shape == (64, 3)
    assert sel4.fidelity_refit is not None and sel4.fidelity_refit <= sel4.fidelity_truncated + 1e-10


def test_select_top_k_refit_and_budget_vs_rank() -> None:
    ds = load_sklearn_digits(classes=(3, 8), seed=42)
    basis = fit_pca(ds.X_train, rank=10)
    w = fit_lda(project(ds.X_train, basis), ds.y_train).w
    sol = solve_sspoc(basis.Psi, w, mode="equality")

    sel_lt = select_top_k(sol.weights, k=5, Psi=basis.Psi, w=w, refit=True)
    assert sel_lt.k == 5 and sel_lt.fidelity_refit is not None
    assert 1e-4 < sel_lt.fidelity_refit <= sel_lt.fidelity_truncated + 1e-10

    sel_ge = select_top_k(sol.weights, k=20, Psi=basis.Psi, w=w, refit=True)
    assert sel_ge.k == 20 and sel_ge.fidelity_refit is not None
    assert sel_ge.fidelity_refit <= sel_ge.fidelity_truncated + 1e-10
    if sel_ge.support_rank == 10:
        assert sel_ge.fidelity_refit < 1e-6

    assert select_top_k(np.zeros(8), k=3, Psi=np.eye(8, 2), w=np.array([1.0, 0.0]), refit=False).indices.tolist() == [0, 1, 2]
    for bad in ([0, 0, 1], [0, 10]):
        with pytest.raises(ValueError):
            validate_sensor_indices(bad, n_features=10)


def test_downstream_classifiers_and_constant_feature_safety() -> None:
    X_const, y_const = np.zeros((40, 5), dtype=np.float64), np.array([0] * 25 + [1] * 15, dtype=np.int64)
    for name, extra in [
        ("lda", {}), ("mlp", {"mlp_hidden_layer_sizes": (32,)}),
        ("sspoc_direct", {"pca_mean_subset": np.zeros(5), "sensor_weights_subset": np.ones(5)}),
    ]:
        clf = fit_downstream_classifier(name, X_const, y_const, seed=42, **extra)
        assert clf.is_degenerate and np.all(clf.predict(X_const[:10]) == 0)

    ds = load_sklearn_digits(classes=(3, 8), seed=42)
    basis = fit_pca(ds.X_train, rank=10)
    w = fit_lda(project(ds.X_train, basis), ds.y_train).w
    sel = select_top_k(solve_sspoc(basis.Psi, w).weights, k=10, Psi=basis.Psi, w=w)
    X_tr, X_te = ds.X_train[:, sel.indices], ds.X_test[:, sel.indices]
    for name, extra in [
        ("lda", {}), ("mlp", {"mlp_hidden_layer_sizes": (32,), "mlp_max_iter": 1000}),
        ("mlp", {"mlp_hidden_layer_sizes": (100,), "mlp_max_iter": 1000}),
        ("sspoc_direct", {"pca_mean_subset": basis.mean[sel.indices], "sensor_weights_subset": sel.effective_weights[sel.indices]}),
    ]:
        clf = fit_downstream_classifier(name, X_tr, ds.y_train, seed=42, **extra)
        assert not clf.is_degenerate and float(np.mean(clf.predict(X_te) == ds.y_test)) > 0.75


def test_exact_count_split_and_run_experiment_smoke(tmp_path: Path) -> None:
    ds = load_sklearn_digits(classes=(0, 1, 2, 3), split=(60, 20, 20), seed=42)
    assert (ds.X_train.shape[0], ds.X_val.shape[0], ds.X_test.shape[0]) == (60, 20, 20)
    assert set(ds.train_indices).isdisjoint(ds.val_indices) and set(ds.train_indices).isdisjoint(ds.test_indices)
    assert set(ds.val_indices).isdisjoint(ds.test_indices)

    cfg = ExperimentConfig(
        name="smoke_digits_01", dataset="sklearn_digits", classes=(0, 1), seeds=(42,),
        split=SplitConfig(0.6, 0.2, 0.2), pca_rank=10, sensor_budgets=(5, 10, 20), n_random_draws=3,
        classifier="lda", selection=SelectionConfig(baseline_solver="equality_l1", refit_on_support=True),
        output_dir=str(tmp_path / "smoke"),
    )
    res = run_experiment(cfg)
    out = Path(res["output_dir"])
    for rel in ("resolved_config.yaml", "results_detailed.json", "results_summary.csv", "results_aggregated.csv", "plots/accuracy_vs_k.png"):
        assert (out / rel).exists()
    agg = res["aggregated_df"]
    sspoc_k5 = float(agg[(agg["method"] == "sspoc") & (agg["k"] == 5)]["test_accuracy_mean"].iloc[0])
    rand_k5 = float(agg[(agg["method"] == "random") & (agg["k"] == 5)]["test_accuracy_mean"].iloc[0])
    assert sspoc_k5 >= 0.90 and sspoc_k5 >= rand_k5


def test_pysensors_style_sspoc_estimator() -> None:
    ds = load_sklearn_digits(classes=(0, 1, 2, 3), seed=42)
    model = SSPOC(pca_rank=10, n_sensors=8, classifier="lda", seed=42).fit(ds.X_train, ds.y_train)
    assert model.selected_sensors.shape == (8,) and model.predict(ds.X_test).shape == ds.y_test.shape
    assert model.score(ds.X_test, ds.y_test) > 0.75

    sol_ref, basis_ref, prev_idx = model.solution_, model.basis_, model.selected_sensors.copy()
    model.update_sensors(n_sensors=16)
    assert model.solution_ is sol_ref and model.basis_ is basis_ref
    assert model.selected_sensors.shape == (16,) and not np.array_equal(model.selected_sensors, prev_idx)

    model.update_sensors(threshold=0.1)
    assert model.solution_ is sol_ref and model.selected_sensors.size > 0
    assert np.all(sensor_importance_scores(model.solution_.weights)[model.selected_sensors] > 0.1)

    for reg, params in [
        ("none", {}),
        ("spatial_min_dist", {"d_min": 2.0}),
        ("corr_pairwise", {"beta": 0.05, "n_restarts": 1}),
    ]:
        est = SSPOC(pca_rank=10, n_sensors=10, regularizer=reg, reg_params=params, image_shape=(8, 8), seed=42).fit(
            ds.X_train, ds.y_train
        )
        assert est.selected_sensors.shape == (10,) and est.score(ds.X_test, ds.y_test) > 0.70
