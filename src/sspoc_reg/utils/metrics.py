"""Evaluation metrics: classification, spatial dispersion, and held-out redundancy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from sspoc_reg.utils.data import index_to_coords


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute classification accuracy and balanced accuracy."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compute_spatial_metrics(
    indices: Sequence[int] | np.ndarray,
    image_shape: tuple[int, int],
) -> dict[str, float]:
    """Compute minimum, mean, and maximum pairwise Euclidean distance among selected sensors."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size < 2:
        return {
            "spatial_min_dist": float("nan"),
            "spatial_mean_dist": float("nan"),
            "spatial_max_dist": float("nan"),
        }
    coords = index_to_coords(idx, image_shape).astype(np.float64)
    dists = pdist(coords, metric="euclidean")
    return {
        "spatial_min_dist": float(np.min(dists)),
        "spatial_mean_dist": float(np.mean(dists)),
        "spatial_max_dist": float(np.max(dists)),
    }


def compute_heldout_redundancy(
    X_heldout: np.ndarray,
    indices: Sequence[int] | np.ndarray,
) -> dict[str, float | int]:
    """Compute pairwise |Pearson correlation| among selected pixels on held-out data.

    Zero-variance columns are assigned 0.0 pairwise correlation (never NaN) and counted
    explicitly in `n_zero_var_selected`. Reporting-only; never fed back into selection.
    """
    idx = np.asarray(indices, dtype=np.int64)
    k = int(idx.size)
    if k == 0:
        return {
            "redundancy_mean_abs_corr": float("nan"),
            "redundancy_max_abs_corr": float("nan"),
            "n_zero_var_selected": 0,
        }

    X_sub = np.asarray(X_heldout[:, idx], dtype=np.float64)
    stds = np.std(X_sub, axis=0)
    non_const = stds > 1e-12
    n_zero_var = int(np.sum(~non_const))

    if k < 2:
        return {
            "redundancy_mean_abs_corr": float("nan"),
            "redundancy_max_abs_corr": float("nan"),
            "n_zero_var_selected": n_zero_var,
        }

    corr = np.zeros((k, k), dtype=np.float64)
    if int(np.sum(non_const)) >= 2:
        X_nc = X_sub[:, non_const]
        X_nc_z = (X_nc - np.mean(X_nc, axis=0)) / stds[non_const]
        sub_corr = np.clip((X_nc_z.T @ X_nc_z) / float(X_nc_z.shape[0]), -1.0, 1.0)
        nc_pos = np.where(non_const)[0]
        corr[np.ix_(nc_pos, nc_pos)] = np.abs(sub_corr)

    tri_u = corr[np.triu_indices(k, k=1)]
    return {
        "redundancy_mean_abs_corr": float(np.mean(tri_u)),
        "redundancy_max_abs_corr": float(np.max(tri_u)),
        "n_zero_var_selected": n_zero_var,
    }
