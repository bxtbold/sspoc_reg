"""Unit tests for deterministic test-time corruptions and distribution shifts."""

from __future__ import annotations

import numpy as np

from sspoc_reg.utils.corruptions import (
    add_gaussian_noise,
    apply_patch_occlusion,
    apply_rotation,
    apply_sensor_dropout,
    apply_translation,
)


def test_corruptions_zero_severity_identity_and_determinism() -> None:
    X, shape = np.random.default_rng(11).uniform(0.0, 1.0, size=(12, 64)), (8, 8)
    assert np.array_equal(add_gaussian_noise(X, 0.0, np.random.default_rng(1)), X)
    assert np.array_equal(apply_sensor_dropout(X[:, :10], 0.0, 0.5, np.random.default_rng(1)), X[:, :10])
    assert np.array_equal(apply_patch_occlusion(X, shape, 0, np.random.default_rng(1)), X)
    assert np.array_equal(apply_translation(X, shape, 0.0, np.random.default_rng(1)), X)
    assert np.array_equal(apply_rotation(X, shape, 0.0, np.random.default_rng(1)), X)

    for fn, expected_shape in (
        (lambda r: add_gaussian_noise(X, 0.2, r), X.shape),
        (lambda r: apply_sensor_dropout(X[:, :10], 0.3, np.zeros(10), r), (12, 10)),
        (lambda r: apply_patch_occlusion(X, shape, 3, r), X.shape),
        (lambda r: apply_translation(X, shape, 1.5, r), X.shape),
        (lambda r: apply_rotation(X, shape, 15.0, r), X.shape),
    ):
        out1, out2 = fn(np.random.default_rng(99)), fn(np.random.default_rng(99))
        assert np.array_equal(out1, out2) and out1.shape == expected_shape and np.all(np.isfinite(out1))


def test_dropout_and_occlusion_behavior() -> None:
    X = np.ones((20, 64), dtype=np.float64)
    dropped = apply_sensor_dropout(X[:, :10], drop_prob=1.0, fill_values=np.full(10, -3.0), rng=np.random.default_rng(2))
    assert np.all(dropped == -3.0)
    occluded = apply_patch_occlusion(X, (8, 8), patch_size=3, rng=np.random.default_rng(3), fill_value=0.0)
    assert np.all(np.sum(occluded == 0.0, axis=1) == 9)
