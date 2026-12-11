"""PySensors-style scikit-learn estimator for baseline and regularized SSPOC."""

from __future__ import annotations

from typing import Any

import numpy as np

from sspoc_reg.classifiers import fit_downstream_classifier
from sspoc_reg.lda import fit_lda
from sspoc_reg.pca import fit_pca, project
from sspoc_reg.regularizers import (
    compute_train_correlation_matrix,
    select_min_distance_greedy,
    solve_redundancy_pairwise_sspoc,
)
from sspoc_reg.selection import (
    build_selection_result,
    select_top_k,
    sensor_importance_scores,
)
from sspoc_reg.sspoc import solve_sspoc

_VALID_REGULARIZERS = frozenset({"none", "spatial_min_dist", "corr_pairwise"})


class SSPOC:
    """PySensors-inspired SSPOC estimator supporting spatial and correlation regularizers."""

    def __init__(
        self,
        pca_rank: int = 30,
        n_sensors: int | None = 40,
        threshold: float | None = None,
        mode: str = "equality",
        lam: float = 5e-3,
        l1_penalty: float = 0.0,
        regularizer: str = "none",
        reg_params: dict[str, Any] | None = None,
        image_shape: tuple[int, int] | None = None,
        classifier: str = "lda",
        lda_shrinkage: float = 1e-4,
        mlp_hidden: tuple[int, ...] = (100,),
        seed: int = 42,
    ) -> None:
        if regularizer not in _VALID_REGULARIZERS:
            raise ValueError(f"Unknown regularizer={regularizer!r}; expected {sorted(_VALID_REGULARIZERS)}")
        if mode not in {"equality", "relaxed"}:
            raise ValueError(f"mode must be 'equality' or 'relaxed', got {mode!r}")
        self.pca_rank, self.n_sensors, self.threshold = pca_rank, n_sensors, threshold
        self.mode, self.lam, self.l1_penalty = mode, lam, l1_penalty
        self.regularizer, self.reg_params = regularizer, dict(reg_params or {})
        self.image_shape, self.classifier = image_shape, classifier
        self.lda_shrinkage, self.mlp_hidden, self.seed = lda_shrinkage, mlp_hidden, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> SSPOC:
        """Fit PCA, LDA, continuous SSPOC weights once, then select sensors and fit classifier."""
        X_arr, y_arr = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)
        if self.regularizer == "spatial_min_dist" and self.image_shape is None:
            raise ValueError("image_shape is required for regularizer='spatial_min_dist'")
        self._X_train, self._y_train = X_arr, y_arr
        self.basis_ = fit_pca(X_arr, rank=self.pca_rank)
        self.lda_ = fit_lda(project(X_arr, self.basis_), y_arr, shrinkage=self.lda_shrinkage, cross_check_sklearn=False)
        self._target_w = self.lda_.w if self.lda_.n_components == 1 else self.lda_.W
        self.corr_matrix_ = (
            compute_train_correlation_matrix(X_arr)[0] if self.regularizer == "corr_pairwise" else None
        )
        p = self.reg_params
        if self.regularizer == "corr_pairwise":
            assert self.corr_matrix_ is not None
            self.solution_ = solve_redundancy_pairwise_sspoc(
                self.basis_.Psi, self._target_w, self.corr_matrix_, lam=self.lam,
                beta=float(p.get("beta", 0.005)), n_restarts=int(p.get("n_restarts", 3)), seed=self.seed,
            )
        else:
            self.solution_ = solve_sspoc(
                self.basis_.Psi, self._target_w, mode=self.mode, lam=self.lam, l1_penalty=self.l1_penalty
            )
        return self.update_sensors(n_sensors=self.n_sensors, threshold=self.threshold)

    def update_sensors(self, n_sensors: int | None = None, threshold: float | None = None) -> SSPOC:
        """Update selected sensor subset and refit classifier without re-solving PCA/LDA/SSPOC."""
        if not hasattr(self, "solution_"):
            raise RuntimeError("SSPOC must be fitted before calling update_sensors.")
        weights, Psi, w, p = self.solution_.weights, self.basis_.Psi, self._target_w, self.reg_params
        if threshold is not None and n_sensors is None:
            scores = sensor_importance_scores(weights)
            passing = np.where(scores > float(threshold))[0]
            if passing.size == 0:
                raise ValueError(f"No sensors have importance score > threshold={threshold}")
            sel = build_selection_result(
                passing[np.lexsort((passing, -scores[passing]))], weights, Psi, w,
                refit=True, threshold=float(threshold), method_class="threshold_selection",
            )
        else:
            k = int(n_sensors) if n_sensors is not None else min(self.basis_.rank, self.basis_.n_features)
            if self.regularizer == "spatial_min_dist":
                assert self.image_shape is not None
                sel = select_min_distance_greedy(
                    weights, k, self.image_shape, float(p.get("d_min", 1.2)), Psi, w, metric=str(p.get("metric", "euclidean"))
                )
            else:
                sel = select_top_k(weights, k=k, Psi=Psi, w=w)

        self.selection_ = sel
        self.selected_sensors = sel.indices.astype(np.int64, copy=True)
        extra = (
            {"pca_mean_subset": self.basis_.mean[self.selected_sensors], "sensor_weights_subset": sel.effective_weights[self.selected_sensors]}
            if self.classifier == "sspoc_direct" else {}
        )
        self.classifier_ = fit_downstream_classifier(
            self.classifier, self._X_train[:, self.selected_sensors], self._y_train,
            seed=self.seed, mlp_hidden_layer_sizes=self.mlp_hidden, **extra,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using only the selected sensor columns."""
        if not hasattr(self, "classifier_"):
            raise RuntimeError("SSPOC must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        return self.classifier_.predict((X_arr[None, :] if X_arr.ndim == 1 else X_arr)[:, self.selected_sensors])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on `(X, y)`."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
