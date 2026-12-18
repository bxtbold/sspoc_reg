"""Unit tests for spatial separation and correlation redundancy regularizers."""

from __future__ import annotations

import numpy as np
import pytest

from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import fit_pca, project
from sspoc_reg.regularizers import (
    compute_train_correlation_matrix,
    greedy_min_distance_indices,
    pairwise_distance_matrix,
    select_min_distance_greedy,
    solve_redundancy_pairwise_sspoc,
)
from sspoc_reg.selection import select_top_k, sensor_importance_scores
from sspoc_reg.sspoc import solve_sspoc
from sspoc_reg.utils.data import load_sklearn_digits
from sspoc_reg.utils.metrics import compute_heldout_redundancy, compute_spatial_metrics


def test_spatial_min_distance_greedy_metrics_and_infeasibility() -> None:
    ds = load_sklearn_digits(classes=(3, 8), seed=42)
    basis = fit_pca(ds.X_train, rank=10)
    w = fit_lda(project(ds.X_train, basis), ds.y_train).w
    sol = solve_sspoc(basis.Psi, w, mode="equality")

    sel_0 = select_min_distance_greedy(sol.weights, 10, (8, 8), 0.0, basis.Psi, w)
    assert np.array_equal(sel_0.indices, select_top_k(sol.weights, k=10, Psi=basis.Psi, w=w).indices)
    for d_min in (1.5, 2.0, 2.5):
        sel_sp = select_min_distance_greedy(sol.weights, 8, (8, 8), d_min, basis.Psi, w)
        assert sel_sp.k == 8 and compute_spatial_metrics(sel_sp.indices, (8, 8))["spatial_min_dist"] >= d_min - 1e-12
    for metric in ("cityblock", "chebyshev"):
        sel_m = select_min_distance_greedy(sol.weights, 8, (8, 8), 2.0, basis.Psi, w, metric=metric)
        sub = pairwise_distance_matrix((8, 8), metric=metric)[np.ix_(sel_m.indices, sel_m.indices)]
        assert float(np.min(sub[np.triu_indices(8, k=1)])) >= 2.0 - 1e-12
    assert greedy_min_distance_indices(sensor_importance_scores(sol.weights), 40, pairwise_distance_matrix((8, 8)), 3.0) is None
    with pytest.raises(ValueError, match="Infeasible spatial constraint"):
        select_min_distance_greedy(sol.weights, 40, (8, 8), 3.0, basis.Psi, w)


@pytest.mark.parametrize("classes", [(3, 8), (0, 1, 2, 3)])
def test_correlation_matrix_and_pairwise_1d_and_multiclass(classes: tuple[int, ...]) -> None:
    ds = load_sklearn_digits(classes=classes, seed=42)
    C, non_const = compute_train_correlation_matrix(ds.X_train)
    assert C.shape == (64, 64) and not np.any(np.isnan(C)) and not np.all(non_const)
    assert np.allclose(np.diag(C), 0.0) and np.allclose(C, C.T)

    basis = fit_pca(ds.X_train, rank=10)
    lda_res = fit_lda(project(ds.X_train, basis), ds.y_train)
    target, lam = (lda_res.w if len(classes) == 2 else lda_res.W), 5e-3
    sol_rel = solve_sspoc(basis.Psi, target, mode="relaxed", lam=lam)

    s0 = solve_redundancy_pairwise_sspoc(basis.Psi, target, C, lam=lam, beta=0.0, n_restarts=2, seed=42)
    assert s0.weights.shape == sol_rel.weights.shape
    assert np.isclose(s0.objective_value, sol_rel.objective_value, atol=1e-4)
    assert np.allclose(s0.weights, sol_rel.weights, atol=2e-2)

    sp = solve_redundancy_pairwise_sspoc(basis.Psi, target, C, lam=lam, beta=0.5, n_restarts=1, seed=42, warm_start=sol_rel.weights)
    assert sp.weights.shape == sol_rel.weights.shape and np.all(np.isfinite(sp.weights))
    r0, rp = sensor_importance_scores(s0.weights), sensor_importance_scores(sp.weights)
    assert 0.5 * float(rp @ C @ rp) < 0.5 * float(r0 @ C @ r0)
    red = compute_heldout_redundancy(ds.X_test, select_top_k(sp.weights, 10, basis.Psi, target).indices)
    assert 0.0 <= float(red["redundancy_mean_abs_corr"]) <= 1.0
