"""Strict zero-leakage tests ensuring val/test never influence fitting or sensor selection."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sspoc_reg import SSPOC
from sspoc_reg.classifiers import fit_downstream_classifier
from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import fit_pca, project
from sspoc_reg.regularizers import (
    compute_train_correlation_matrix,
    select_min_distance_greedy,
    solve_redundancy_pairwise_sspoc,
)
from sspoc_reg.selection import select_top_k
from sspoc_reg.sspoc import solve_sspoc
from sspoc_reg.utils.data import DatasetSplit, load_sklearn_digits


def _corrupt_val_test(ds: DatasetSplit, seed: int = 999) -> DatasetSplit:
    rng = np.random.default_rng(seed)
    return replace(
        ds, X_train=ds.X_train.copy(), y_train=ds.y_train.copy(),
        X_val=rng.normal(loc=1e5, scale=1e4, size=ds.X_val.shape), y_val=(ds.y_val + 1) % ds.n_classes,
        X_test=rng.normal(loc=-1e5, scale=1e4, size=ds.X_test.shape), y_test=(ds.y_test + 1) % ds.n_classes,
    )


def test_stratified_split_disjoint_and_balanced() -> None:
    ds = load_sklearn_digits(classes=(0, 1, 2, 3), split=(0.6, 0.2, 0.2), seed=42)
    tr, va, te = set(ds.train_indices.tolist()), set(ds.val_indices.tolist()), set(ds.test_indices.tolist())
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    for cls in range(ds.n_classes):
        p_tr = float(np.mean(ds.y_train == cls))
        assert abs(p_tr - float(np.mean(ds.y_val == cls))) < 0.05
        assert abs(p_tr - float(np.mean(ds.y_test == cls))) < 0.05


def test_mutating_val_and_test_has_zero_effect_on_all_components() -> None:
    ds_clean = load_sklearn_digits(classes=(3, 8), seed=42)
    ds_corrupted = _corrupt_val_test(ds_clean, seed=1001)

    def _fit_all(ds: DatasetSplit):
        basis = fit_pca(ds.X_train, rank=10)
        lda = fit_lda(project(ds.X_train, basis), ds.y_train)
        sol = solve_sspoc(basis.Psi, lda.w, mode="equality")
        sel = select_top_k(sol.weights, k=10, Psi=basis.Psi, w=lda.w, refit=True)
        clf = fit_downstream_classifier("lda", ds.X_train[:, sel.indices], ds.y_train, seed=42)
        sel_sp = select_min_distance_greedy(sol.weights, 8, ds.image_shape, 1.5, basis.Psi, lda.w)
        C_tr, _ = compute_train_correlation_matrix(ds.X_train)
        sol_corr_pw = solve_redundancy_pairwise_sspoc(basis.Psi, lda.w, C_tr, lam=5e-3, beta=0.1, n_restarts=1, seed=42)
        est = SSPOC(
            pca_rank=10, n_sensors=8, regularizer="spatial_min_dist",
            reg_params={"d_min": 2.0}, image_shape=ds.image_shape, seed=42,
        ).fit(ds.X_train, ds.y_train)
        return (
            basis.mean, basis.Psi, lda.w, sol.weights, sel.indices,
            clf.predict(ds_clean.X_test[:, sel.indices]),
            sel_sp.indices, C_tr, sol_corr_pw.weights,
            est.selected_sensors, est.solution_.weights, est.predict(ds_clean.X_test),
        )

    for a, b in zip(_fit_all(ds_clean), _fit_all(ds_corrupted)):
        assert np.allclose(a, b, atol=1e-12)
