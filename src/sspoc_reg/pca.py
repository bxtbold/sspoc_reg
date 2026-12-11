"""PCA / truncated SVD basis learning strictly on centered training data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PCABasis:
    """Orthonormal PCA subspace learned from training observations.

    Notation matches Section 2 of the project spec:
        mean (mu): shape (n,) — training feature mean
        components (Psi): shape (n, r) — orthonormal columns, Psi.T @ Psi == I_r
    """

    mean: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray
    explained_variance_ratio: np.ndarray
    n_samples_fit: int
    effective_rank: int

    @property
    def n_features(self) -> int:
        return int(self.components.shape[0])

    @property
    def rank(self) -> int:
        return int(self.components.shape[1])

    @property
    def Psi(self) -> np.ndarray:
        """Alias for `components` matching mathematical notation Ψ ∈ R^(n×r)."""
        return self.components


def _deterministic_column_signs(V: np.ndarray) -> np.ndarray:
    """Flip column signs so the largest-magnitude entry in each column is positive."""
    V_out = V.copy()
    for j in range(V_out.shape[1]):
        idx = int(np.argmax(np.abs(V_out[:, j])))
        if V_out[idx, j] < 0.0:
            V_out[:, j] *= -1.0
    return V_out


def fit_pca(X_train: np.ndarray, rank: int) -> PCABasis:
    """Fit an orthonormal rank-r PCA basis via SVD on centered training data.

    Args:
        X_train: Training data of shape (m, n), rows are samples.
        rank: Number of principal components r, with 1 <= r <= min(m, n).

    Returns:
        PCABasis with training mean mu of shape (n,) and Psi of shape (n, r).
    """
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X_train must be 2D (m, n), got shape {X.shape}")
    m, n = X.shape
    max_rank = min(m, n)
    if not (1 <= rank <= max_rank):
        raise ValueError(f"PCA rank must satisfy 1 <= rank <= min(m, n)={max_rank}, got {rank}")

    mean = np.mean(X, axis=0)
    Xc = X - mean
    _, singular_values_full, vt = np.linalg.svd(Xc, full_matrices=False)

    Psi = _deterministic_column_signs(vt[:rank, :].T)
    s_top = singular_values_full[:rank].copy()

    total_energy = float(np.sum(singular_values_full ** 2))
    if total_energy > 0.0:
        explained_ratio = (s_top ** 2) / total_energy
    else:
        explained_ratio = np.zeros_like(s_top)

    tol = 1e-12 * max(float(singular_values_full[0]), 1.0) if singular_values_full.size > 0 else 0.0
    effective_rank = int(np.sum(singular_values_full > tol))

    # Numerical sanity check: Psi.T @ Psi == I_r
    gram_err = float(np.max(np.abs(Psi.T @ Psi - np.eye(rank))))
    if gram_err > 1e-8:
        raise RuntimeError(f"PCA basis orthonormality failed: max |Psi^T Psi - I| = {gram_err:.2e}")

    return PCABasis(
        mean=mean,
        components=Psi,
        singular_values=s_top,
        explained_variance_ratio=explained_ratio,
        n_samples_fit=m,
        effective_rank=effective_rank,
    )


def project(X: np.ndarray, basis: PCABasis) -> np.ndarray:
    """Project sample(s) into PCA coordinates: a = Ψᵀ(x - μ).

    Supports 1D input (n,) -> (r,) or 2D input (m, n) -> (m, r).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != basis.n_features:
            raise ValueError(f"Expected vector of length {basis.n_features}, got {arr.shape[0]}")
        return (arr - basis.mean) @ basis.components
    if arr.ndim == 2:
        if arr.shape[1] != basis.n_features:
            raise ValueError(f"Expected matrix with {basis.n_features} columns, got {arr.shape[1]}")
        return (arr - basis.mean) @ basis.components
    raise ValueError(f"X must be 1D or 2D, got shape {arr.shape}")


def reconstruct(A: np.ndarray, basis: PCABasis) -> np.ndarray:
    """Reconstruct sample(s) from PCA coordinates: x_hat = μ + Ψ a.

    Supports 1D input (r,) -> (n,) or 2D input (m, r) -> (m, n).
    """
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != basis.rank:
            raise ValueError(f"Expected PCA vector of length {basis.rank}, got {arr.shape[0]}")
        return basis.mean + arr @ basis.components.T
    if arr.ndim == 2:
        if arr.shape[1] != basis.rank:
            raise ValueError(f"Expected PCA matrix with {basis.rank} columns, got {arr.shape[1]}")
        return basis.mean + arr @ basis.components.T
    raise ValueError(f"A must be 1D or 2D, got shape {arr.shape}")
