"""Exact-budget sensor support selection, truncation, and support-restricted refit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SelectionResult:
    """Discrete sensor subset of exact size k plus fidelity diagnostics.

    Works uniformly for binary (1D weights/targets) and multiclass (2D weights/targets).

    Attributes:
        indices: Unique selected sensor indices in [0, n), shape (k,), ordered by selection.
        weights_full: Continuous sparse weights s (or S) before truncation, shape (n,) or (n, d).
        weights_truncated: Weights restricted to `indices` (zeros elsewhere), same shape as weights_full.
        weights_refit: Support-restricted least-squares refit weights (or None), shape (n,) or (n, d).
        fidelity_pre: ||Psi^T weights_full - w|| (L2 binary / Frobenius multiclass), or NaN if non-weight scores.
        fidelity_truncated: ||Psi^T weights_truncated - w||, or NaN if non-weight scores.
        fidelity_refit: ||Psi^T weights_refit - w|| (or None if refit=False).
        support_size_raw: Number of sensors in `weights_full` with norm > threshold.
        threshold: Magnitude threshold used for `support_size_raw`.
        support_rank: Matrix rank of Psi[indices, :].T (useful when k < r or collinear).
        method_class: Explicit algorithmic class label for fair comparison reporting.
    """

    indices: np.ndarray
    weights_full: np.ndarray
    weights_truncated: np.ndarray
    weights_refit: np.ndarray | None
    fidelity_pre: float
    fidelity_truncated: float
    fidelity_refit: float | None
    support_size_raw: int
    threshold: float
    support_rank: int
    method_class: str

    @property
    def k(self) -> int:
        return int(self.indices.shape[0])

    @property
    def effective_weights(self) -> np.ndarray:
        """Return refit weights if available, otherwise truncated weights."""
        return self.weights_refit if self.weights_refit is not None else self.weights_truncated


def sensor_importance_scores(weights: np.ndarray) -> np.ndarray:
    """Compute scalar importance |s_i| (1D) or ||S[i, :]||_2 (2D) per candidate sensor."""
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim == 1:
        return np.abs(arr)
    if arr.ndim == 2:
        return np.linalg.norm(arr, axis=1)
    raise ValueError(f"weights must be 1D (n,) or 2D (n, d), got shape {arr.shape}")


def validate_sensor_indices(
    indices: np.ndarray | list[int],
    n_features: int,
    expected_k: int | None = None,
) -> np.ndarray:
    """Validate that selected sensor indices are 1D, unique, integer, and in [0, n)."""
    arr = np.asarray(indices, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Selected indices must be 1D, got shape {arr.shape}")
    if expected_k is not None and arr.shape[0] != expected_k:
        raise ValueError(f"Expected exactly {expected_k} sensors, got {arr.shape[0]}")
    if arr.size > 0:
        if np.any(arr < 0) or np.any(arr >= n_features):
            raise ValueError(f"Sensor indices out of bounds [0, {n_features}): {arr.tolist()}")
        if np.unique(arr).size != arr.size:
            raise ValueError(f"Duplicate sensor indices detected: {arr.tolist()}")
    return arr


def refit_weights_on_support(
    Psi: np.ndarray,
    w: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Solve support-restricted least squares: min_{S_J} ||Psi[J, :]^T S_J - W||_F.

    Works identically for binary w ∈ R^r and multiclass W ∈ R^(r×d).
    """
    Psi_arr = np.asarray(Psi, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    n = Psi_arr.shape[0]
    idx = validate_sensor_indices(indices, n)

    A_sub = Psi_arr[idx, :].T  # shape (r, k)
    s_sub, _, rank, _ = np.linalg.lstsq(A_sub, w_arr, rcond=None)

    s_refit = np.zeros((n,) + w_arr.shape[1:], dtype=np.float64)
    s_refit[idx] = s_sub
    residual = float(np.linalg.norm(Psi_arr.T @ s_refit - w_arr))
    return s_refit, residual, int(rank)


def build_selection_result(
    indices: np.ndarray | list[int],
    weights_full: np.ndarray,
    Psi: np.ndarray,
    w: np.ndarray,
    refit: bool = True,
    threshold: float = 1e-6,
    method_class: str = "custom",
    compute_pre_fidelity: bool = True,
) -> SelectionResult:
    """Package validated sensor indices into a SelectionResult with truncation & refit diagnostics."""
    Psi_arr = np.asarray(Psi, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    full_arr = np.asarray(weights_full, dtype=np.float64)
    n = Psi_arr.shape[0]
    if full_arr.shape[0] != n:
        raise ValueError(f"weights length {full_arr.shape[0]} does not match Psi rows {n}")

    idx = validate_sensor_indices(indices, n)
    s_trunc = np.zeros_like(full_arr, dtype=np.float64)
    s_trunc[idx] = full_arr[idx]

    expected_w_shape = (n,) + w_arr.shape[1:]
    if compute_pre_fidelity and full_arr.shape == expected_w_shape:
        fid_pre = float(np.linalg.norm(Psi_arr.T @ full_arr - w_arr))
        fid_trunc = float(np.linalg.norm(Psi_arr.T @ s_trunc - w_arr))
    else:
        fid_pre = float("nan")
        fid_trunc = float("nan")

    scores = sensor_importance_scores(full_arr)
    support_raw = int(np.sum(scores > threshold))

    if refit:
        s_refit, fid_refit, support_rank = refit_weights_on_support(Psi_arr, w_arr, idx)
    else:
        s_refit = None
        fid_refit = None
        support_rank = int(np.linalg.matrix_rank(Psi_arr[idx, :].T))

    return SelectionResult(
        indices=idx,
        weights_full=full_arr.copy(),
        weights_truncated=s_trunc,
        weights_refit=s_refit,
        fidelity_pre=fid_pre,
        fidelity_truncated=fid_trunc,
        fidelity_refit=fid_refit,
        support_size_raw=support_raw,
        threshold=float(threshold),
        support_rank=support_rank,
        method_class=method_class,
    )


def select_top_k(
    weights: np.ndarray,
    k: int,
    Psi: np.ndarray,
    w: np.ndarray,
    refit: bool = True,
    threshold: float = 1e-6,
    method_class: str = "convex_sparse_top_k",
) -> SelectionResult:
    """Select exact budget k sensors by largest |s_i| (or ||S[i, :]||_2) with optional LS refit.

    Ties are broken deterministically by smallest pixel index.
    """
    weights_arr = np.asarray(weights, dtype=np.float64)
    Psi_arr = np.asarray(Psi, dtype=np.float64)
    n = Psi_arr.shape[0]
    if weights_arr.shape[0] != n:
        raise ValueError(f"weights length {weights_arr.shape[0]} does not match Psi rows {n}")
    if not (1 <= k <= n):
        raise ValueError(f"Budget k must satisfy 1 <= k <= {n}, got {k}")

    scores = sensor_importance_scores(weights_arr)
    order = np.lexsort((np.arange(n), -scores))
    return build_selection_result(
        indices=order[:k],
        weights_full=weights_arr,
        Psi=Psi_arr,
        w=w,
        refit=refit,
        threshold=threshold,
        method_class=method_class,
    )


def select_random_k(
    n_features: int,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw k unique random sensor indices uniformly without replacement."""
    if not (1 <= k <= n_features):
        raise ValueError(f"Budget k must satisfy 1 <= k <= {n_features}, got {k}")
    indices = rng.choice(n_features, size=k, replace=False).astype(np.int64)
    return validate_sensor_indices(indices, n_features, expected_k=k)
