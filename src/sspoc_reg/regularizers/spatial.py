"""Spatial separation regularizer via greedy minimum-distance selection."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from sspoc_reg.selection import (
    SelectionResult,
    build_selection_result,
    sensor_importance_scores,
)
from sspoc_reg.utils.data import all_pixel_coords

_VALID_METRICS = frozenset({"euclidean", "cityblock", "chebyshev"})


def pairwise_distance_matrix(image_shape: tuple[int, int], metric: str = "euclidean") -> np.ndarray:
    """Compute pairwise pixel distances in C-order, shape (H*W, H*W).

    Supports `euclidean`, `cityblock`/`manhattan`, and `chebyshev`.
    """
    metric_key = "cityblock" if metric == "manhattan" else metric
    if metric_key not in _VALID_METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected 'euclidean', 'cityblock'/'manhattan', or 'chebyshev'")
    coords = all_pixel_coords(image_shape)
    return cdist(coords, coords, metric=metric_key)


def greedy_min_distance_indices(
    scores: np.ndarray,
    k: int,
    dist_matrix: np.ndarray,
    d_min: float = 0.0,
) -> np.ndarray | None:
    """Greedily pick k top-scored indices with pairwise distance >= d_min, or None if infeasible."""
    if d_min < 0.0 or not np.isfinite(d_min):
        raise ValueError(f"d_min must be finite and >= 0, got {d_min}")
    arr = np.asarray(scores, dtype=np.float64)
    n = arr.shape[0]
    if arr.ndim != 1 or not (1 <= k <= n):
        raise ValueError(f"Invalid scores shape {arr.shape} or budget k={k}")

    order = np.lexsort((np.arange(n), -arr))
    if d_min <= 0.0:
        return order[:k].astype(np.int64)

    selected: list[int] = []
    for cand in order:
        c_int = int(cand)
        if all(dist_matrix[c_int, prev] >= d_min - 1e-12 for prev in selected):
            selected.append(c_int)
            if len(selected) == k:
                return np.asarray(selected, dtype=np.int64)
    return None


def select_min_distance_greedy(
    weights: np.ndarray,
    k: int,
    image_shape: tuple[int, int],
    d_min: float,
    Psi: np.ndarray,
    w: np.ndarray,
    refit: bool = True,
    threshold: float = 1e-6,
    metric: str = "euclidean",
) -> SelectionResult:
    """Greedily pick top-scored sensors obeying dist(p_i, p_j) >= d_min for all pairs."""
    weights_arr = np.asarray(weights, dtype=np.float64)
    n = image_shape[0] * image_shape[1]
    if weights_arr.shape[0] != n or not (1 <= k <= n):
        raise ValueError(f"Invalid weights length {weights_arr.shape[0]} or budget k={k} for n={n}")

    D = pairwise_distance_matrix(image_shape, metric=metric)
    selected = greedy_min_distance_indices(sensor_importance_scores(weights_arr), k, D, d_min)
    if selected is None:
        raise ValueError(
            f"Infeasible spatial constraint: could not pack {k} sensors "
            f"on {image_shape} grid at d_min={d_min:.3f} (metric={metric})."
        )
    return build_selection_result(
        selected, weights_arr, Psi, w, refit=refit, threshold=threshold, method_class="greedy_spatial_min_dist"
    )
