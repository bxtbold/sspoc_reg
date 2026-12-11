"""Pluggable downstream classifiers trained strictly on selected sensor columns."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.neural_network import MLPClassifier


@dataclass
class DownstreamModel:
    """Wrapper around a downstream classifier trained on selected columns.

    Safely filters features that have zero variance on the training split (never
    inspecting val/test) and falls back to majority-class prediction if all
    selected pixels are constant on train.
    """

    name: str
    estimator: Any
    active_mask: np.ndarray
    is_degenerate: bool
    fit_time_sec: float
    # Used only by `sspoc_direct`
    pca_mean: np.ndarray | None = None
    sensor_weights: np.ndarray | None = None

    def predict(self, X_subset: np.ndarray) -> np.ndarray:
        X = np.asarray(X_subset, dtype=np.float64)
        if self.name == "sspoc_direct":
            assert self.pca_mean is not None and self.sensor_weights is not None
            proj = (X - self.pca_mean) @ self.sensor_weights
            scores = proj.reshape(-1, 1) if proj.ndim == 1 else proj
            return self.estimator.predict(scores)
        if self.is_degenerate:
            return self.estimator.predict(X)
        return self.estimator.predict(X[:, self.active_mask])


def fit_downstream_classifier(
    name: str,
    X_train_subset: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    pca_mean_subset: np.ndarray | None = None,
    sensor_weights_subset: np.ndarray | None = None,
    mlp_hidden_layer_sizes: tuple[int, ...] = (50,),
    mlp_max_iter: int = 1000,
) -> DownstreamModel:
    """Fit a named downstream classifier on selected training pixels only.

    Supported names:
      - 'lda': sklearn LinearDiscriminantAnalysis(solver='svd') [default]
      - 'mlp': ReLU MLPClassifier (configurable `mlp_hidden_layer_sizes` and `mlp_max_iter`)
      - 'sspoc_direct': LDA fit on sparse projection s_J^T (x_J - mu_J)
    """
    X_tr = np.asarray(X_train_subset, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    if X_tr.ndim != 2:
        raise ValueError(f"X_train_subset must be 2D, got shape {X_tr.shape}")

    t0 = time.perf_counter()

    if name == "sspoc_direct":
        if pca_mean_subset is None or sensor_weights_subset is None:
            raise ValueError("sspoc_direct requires pca_mean_subset and sensor_weights_subset")
        mu_sub = np.asarray(pca_mean_subset, dtype=np.float64)
        s_sub = np.asarray(sensor_weights_subset, dtype=np.float64)
        proj = (X_tr - mu_sub) @ s_sub
        scores = proj.reshape(-1, 1) if proj.ndim == 1 else proj
        active_cols = np.std(scores, axis=0) > 1e-12
        if not np.any(active_cols):
            est = DummyClassifier(strategy="most_frequent").fit(scores, y_tr)
            is_deg = True
        else:
            est = LinearDiscriminantAnalysis(solver="svd").fit(scores, y_tr)
            is_deg = False
        return DownstreamModel(
            name=name,
            estimator=est,
            active_mask=np.ones(X_tr.shape[1], dtype=bool),
            is_degenerate=is_deg,
            fit_time_sec=time.perf_counter() - t0,
            pca_mean=mu_sub.copy(),
            sensor_weights=s_sub.copy(),
        )

    # Identify non-constant columns strictly on training data
    active_mask = np.std(X_tr, axis=0) > 1e-12
    if not np.any(active_mask):
        est = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        return DownstreamModel(
            name=name,
            estimator=est,
            active_mask=active_mask,
            is_degenerate=True,
            fit_time_sec=time.perf_counter() - t0,
        )

    X_active = X_tr[:, active_mask]
    if name == "lda":
        est = LinearDiscriminantAnalysis(solver="svd")
    elif name == "mlp":
        est = MLPClassifier(
            hidden_layer_sizes=mlp_hidden_layer_sizes,
            activation="relu",
            max_iter=mlp_max_iter,
            random_state=seed,
        )
    else:
        raise ValueError(
            f"Unknown classifier={name!r}; expected one of 'lda', 'mlp', 'sspoc_direct'"
        )

    est.fit(X_active, y_tr)
    return DownstreamModel(
        name=name,
        estimator=est,
        active_mask=active_mask,
        is_degenerate=False,
        fit_time_sec=time.perf_counter() - t0,
    )
