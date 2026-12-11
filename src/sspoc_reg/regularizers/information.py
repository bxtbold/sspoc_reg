"""Redundancy-aware sensor selection via training correlation penalties."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sspoc_reg.regularizers._pairwise import solve_pairwise_lbfgs
from sspoc_reg.sspoc import SSPOCSolution


def compute_train_correlation_matrix(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise |Pearson correlation| matrix strictly on X_train.

    Constant (zero-variance) pixels are safely assigned 0.0 correlation (no NaNs),
    and the diagonal is strictly 0.0. Returns `(C_abs, non_const_mask)`.
    """
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"X_train must be 2D with >= 2 rows, got shape {X.shape}")
    n = X.shape[1]
    stds = np.std(X, axis=0)
    non_const = stds > 1e-12

    C_abs = np.zeros((n, n), dtype=np.float64)
    if int(np.sum(non_const)) >= 2:
        X_nc = X[:, non_const]
        X_nc_z = (X_nc - np.mean(X_nc, axis=0)) / stds[non_const]
        sub_corr = np.abs(np.clip((X_nc_z.T @ X_nc_z) / float(X_nc_z.shape[0]), -1.0, 1.0))
        nc_idx = np.where(non_const)[0]
        C_abs[np.ix_(nc_idx, nc_idx)] = sub_corr

    C_abs = 0.5 * (C_abs + C_abs.T)
    np.fill_diagonal(C_abs, 0.0)
    return C_abs, non_const


def solve_redundancy_pairwise_sspoc(
    Psi: np.ndarray,
    w: np.ndarray,
    C_train: np.ndarray,
    lam: float = 1e-3,
    beta: float = 0.05,
    n_restarts: int = 3,
    seed: int = 0,
    warm_start: np.ndarray | None = None,
) -> SSPOCSolution:
    """Solve pairwise correlation-penalized SSPOC via smoothed-norm L-BFGS-B."""
    if beta < 0.0 or not np.isfinite(beta):
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    sol = solve_pairwise_lbfgs(
        Psi=Psi, W=w, lam=lam, Q=beta * np.asarray(C_train, dtype=np.float64),
        n_restarts=n_restarts, seed=seed, warm_start=warm_start,
    )
    return replace(sol, formulation="redundancy_pairwise_lbfgs", metadata={**sol.metadata, "beta": float(beta)})
