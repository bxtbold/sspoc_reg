"""Unit tests for pixel coordinates, PCA basis, and unified binary/multiclass LDA."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import fit_pca, project, reconstruct
from sspoc_reg.utils.data import (
    all_pixel_coords,
    coords_to_index,
    index_to_coords,
    load_sklearn_digits,
)


def test_coordinate_round_trip_and_bounds() -> None:
    shape = (8, 8)
    grid = all_pixel_coords(shape)
    assert grid.shape == (64, 2) and np.array_equal(grid.astype(np.int64), index_to_coords(np.arange(64), shape))

    idx = np.array([0, 7, 8, 27, 63], dtype=np.int64)
    coords = index_to_coords(idx, shape)
    assert coords.tolist() == [[0, 0], [0, 7], [1, 0], [3, 3], [7, 7]]
    assert np.array_equal(coords_to_index(coords, shape), idx)

    for bad_idx in ([-1], [64]):
        with pytest.raises(ValueError):
            index_to_coords(bad_idx, shape)
    for bad_coords in (np.array([[-1, 0]]), np.array([[0, 8]]), np.array([1, 2])):
        with pytest.raises(ValueError):
            coords_to_index(bad_coords, shape)
    with pytest.raises(ValueError):
        all_pixel_coords((0, 8))


def test_pca_orthonormality_centering_and_projection() -> None:
    ds = load_sklearn_digits(classes=(0, 1), seed=42)
    basis = fit_pca(ds.X_train, rank=10)
    assert basis.mean.shape == (64,) and basis.Psi.shape == (64, 10)
    assert np.allclose(basis.mean, ds.X_train.mean(axis=0), atol=1e-12)
    assert np.allclose(basis.Psi.T @ basis.Psi, np.eye(10), atol=1e-10)
    assert np.all(np.diff(basis.singular_values) <= 1e-12)

    A = project(ds.X_train, basis)
    assert A.shape == (ds.X_train.shape[0], 10) and np.allclose(A.mean(axis=0), 0.0, atol=1e-10)
    full = fit_pca(ds.X_train, rank=min(ds.X_train.shape))
    assert np.allclose(reconstruct(project(ds.X_train, full), full), ds.X_train, atol=1e-10)

    a0 = project(ds.X_test[0], basis)
    assert a0.shape == (10,) and np.allclose(a0, project(ds.X_test[:1], basis)[0], atol=1e-12)
    assert np.allclose(reconstruct(a0, basis), reconstruct(a0[None, :], basis)[0], atol=1e-12)
    for bad_rank in (0, 65):
        with pytest.raises(ValueError):
            fit_pca(ds.X_train, rank=bad_rank)


@pytest.mark.parametrize("classes", [(0, 1), (3, 8)])
def test_unified_lda_binary_matches_sklearn(classes: tuple[int, int]) -> None:
    ds = load_sklearn_digits(classes=classes, seed=42)
    A_tr = project(ds.X_train, fit_pca(ds.X_train, rank=10))
    res = fit_lda(A_tr, ds.y_train, shrinkage=1e-4, cross_check_sklearn=True)
    assert res.w.shape == (10,) and np.isclose(np.linalg.norm(res.w), 1.0, atol=1e-10)
    assert res.sklearn_cosine_similarity is not None and res.sklearn_cosine_similarity >= 1.0 - 1e-5
    assert np.dot(res.w, res.class_means[1] - res.class_means[0]) > 0.0
    sk_w = LinearDiscriminantAnalysis(solver="eigen", shrinkage=1e-4).fit(A_tr, ds.y_train).scalings_[:, 0]
    assert abs(float(np.dot(res.w, sk_w / np.linalg.norm(sk_w)))) >= 1.0 - 1e-5


def test_lda_handles_singular_covariance_and_multiclass_subspace() -> None:
    rng = np.random.default_rng(7)
    A0, A1 = rng.normal(size=(15, 3)), rng.normal(loc=2.0, size=(75, 3))
    A = np.vstack([np.hstack([A0, A0[:, :2]]), np.hstack([A1, A1[:, :2]])])
    y = np.array([0] * 15 + [1] * 75, dtype=np.int64)
    res_reg = fit_lda(A, y, shrinkage=1e-3, cross_check_sklearn=True)
    assert np.all(np.isfinite(res_reg.w)) and (res_reg.sklearn_cosine_similarity or 0.0) >= 1.0 - 1e-4
    res_zero = fit_lda(A, y, shrinkage=0.0, cross_check_sklearn=False)
    assert np.all(np.isfinite(res_zero.w)) and np.isclose(np.linalg.norm(res_zero.w), 1.0, atol=1e-10)

    ds = load_sklearn_digits(classes=(0, 1, 2, 3), seed=42)
    A_tr = project(ds.X_train, fit_pca(ds.X_train, rank=15))
    res = fit_lda(A_tr, ds.y_train, shrinkage=1e-4, cross_check_sklearn=True)
    assert res.W.shape == (15, 3) and res.n_components == 3
    assert np.allclose(np.linalg.norm(res.W, axis=0), 1.0, atol=1e-10)
    assert res.sklearn_cosine_similarity is not None and res.sklearn_cosine_similarity >= 0.999
    q1, _ = np.linalg.qr(res.W)
    q2, _ = np.linalg.qr(LinearDiscriminantAnalysis(solver="eigen", shrinkage=1e-4).fit(A_tr, ds.y_train).scalings_[:, :3])
    assert float(np.min(np.linalg.svd(q1.T @ q2, compute_uv=False))) >= 0.999
    with pytest.raises(ValueError):
        _ = res.w
