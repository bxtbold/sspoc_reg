"""Unified nonconvex pairwise-regularized SSPOC solver via smoothed-norm L-BFGS-B."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

from sspoc_reg.sspoc import SSPOCSolution, solve_sspoc


def _validate_pairwise_matrix(Q: np.ndarray, n: int) -> np.ndarray:
    """Validate that Q is finite, symmetric, entrywise nonnegative, with zero diagonal."""
    Q_arr = np.asarray(Q, dtype=np.float64)
    if Q_arr.shape != (n, n) or not np.all(np.isfinite(Q_arr)):
        raise ValueError(f"Q must be finite with shape ({n}, {n}), got {Q_arr.shape}")
    if not np.allclose(Q_arr, Q_arr.T, atol=1e-8):
        raise ValueError("Q must be symmetric")
    if float(np.min(Q_arr)) < -1e-9:
        raise ValueError(f"Q must be entrywise nonnegative, got min={np.min(Q_arr)}")
    if float(np.max(np.abs(np.diag(Q_arr)))) > 1e-9:
        raise ValueError("Q must have zero diagonal")
    Q_sym = np.clip(0.5 * (Q_arr + Q_arr.T), 0.0, None)
    np.fill_diagonal(Q_sym, 0.0)
    return Q_sym


def solve_pairwise_lbfgs(
    Psi: np.ndarray,
    W: np.ndarray,
    lam: float,
    Q: np.ndarray,
    n_restarts: int = 3,
    seed: int = 0,
    maxiter: int = 400,
    eps: float = 1e-6,
    warm_start: np.ndarray | None = None,
) -> SSPOCSolution:
    """Solve pairwise-regularized SSPOC for 1D w (r,) or 2D W (r, d) via L-BFGS-B.

    Minimizes 0.5 ||Psi^T S - W||_F^2 + lam sum_i r_i(S) + 0.5 r(S)^T Q r(S)
    with smoothed row norms r_i(S) = sqrt(||S[i, :]||_2^2 + eps^2).
    """
    Psi_arr = np.asarray(Psi, dtype=np.float64)
    W_raw = np.asarray(W, dtype=np.float64)
    is_1d = W_raw.ndim == 1
    W_2d = W_raw[:, None] if is_1d else W_raw
    if Psi_arr.ndim != 2 or W_2d.ndim != 2 or Psi_arr.shape[1] != W_2d.shape[0] or W_2d.shape[1] < 1:
        raise ValueError(f"Incompatible shapes: Psi {Psi_arr.shape}, W {W_raw.shape}")
    if not (np.all(np.isfinite(Psi_arr)) and np.all(np.isfinite(W_2d))):
        raise ValueError("Psi and W must contain finite values")
    if lam <= 0.0 or not np.isfinite(lam):
        raise ValueError(f"lam must be finite and > 0, got {lam}")
    if n_restarts < 1 or eps <= 0.0 or not np.isfinite(eps):
        raise ValueError(f"Invalid n_restarts={n_restarts} or eps={eps}")

    n, r = Psi_arr.shape
    d = W_2d.shape[1]
    Q_sym = _validate_pairwise_matrix(Q, n)
    eps2 = float(eps) ** 2

    def _exact_obj(S_mat: np.ndarray) -> float:
        res = Psi_arr.T @ S_mat - W_2d
        rn = np.linalg.norm(S_mat, axis=1)
        return 0.5 * float(np.sum(res * res)) + float(lam) * float(np.sum(rn)) + 0.5 * float(rn @ Q_sym @ rn)

    def _obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        S_mat = z.reshape(n, d)
        res = Psi_arr.T @ S_mat - W_2d
        rn = np.sqrt(np.sum(S_mat * S_mat, axis=1) + eps2)
        q_rn = Q_sym @ rn
        val = 0.5 * float(np.sum(res * res)) + float(lam) * float(np.sum(rn)) + 0.5 * float(np.dot(rn, q_rn))
        grad = Psi_arr @ res + ((lam + q_rn) / rn)[:, None] * S_mat
        return val, grad.ravel()

    t0 = time.perf_counter()
    if warm_start is not None:
        ws = np.asarray(warm_start, dtype=np.float64)
        S0 = ws[:, None].copy() if (ws.ndim == 1 and d == 1) else ws.copy()
        if S0.shape != (n, d) or not np.all(np.isfinite(S0)):
            raise ValueError(f"warm_start must be finite with shape {(n, d)}, got {ws.shape}")
    else:
        S0 = np.asarray(solve_sspoc(Psi_arr, W_2d, mode="relaxed", lam=lam).weights, dtype=np.float64).reshape(n, d)

    starts: list[np.ndarray] = [S0.copy()]
    if n_restarts >= 2:
        starts.append(Psi_arr @ W_2d)
    if n_restarts >= 3:
        rng = np.random.default_rng(seed)
        scale = max(float(np.std(S0)), 1e-2)
        starts.extend(S0 + rng.normal(0.0, 0.2 * scale, size=(n, d)) for _ in range(n_restarts - 2))

    options = {"ftol": 1e-12, "gtol": 1e-7, "maxiter": maxiter}
    restart_logs: list[dict[str, Any]] = []
    best_obj, best_S, best_success, best_idx = float("inf"), S0.copy(), False, 0

    for idx, S_init in enumerate(starts):
        init_obj = _exact_obj(S_init)
        opt = minimize(_obj_and_grad, S_init.ravel(), method="L-BFGS-B", jac=True, options=options)
        S_opt = opt.x.reshape(n, d)
        final_obj = _exact_obj(S_opt)
        restart_logs.append(
            {"restart": idx, "init_obj": init_obj, "final_obj": final_obj, "nit": int(opt.nit), "success": bool(opt.success)}
        )
        if final_obj < best_obj:
            best_obj, best_S, best_success, best_idx = final_obj, S_opt, bool(opt.success), idx

    elapsed = time.perf_counter() - t0
    residual = float(np.linalg.norm(Psi_arr.T @ best_S - W_2d, ord="fro"))
    return SSPOCSolution(
        weights=best_S[:, 0].copy() if is_1d else best_S,
        formulation="pairwise_lbfgs",
        solver_name="L-BFGS-B",
        status="optimal" if best_success else "suboptimal",
        solve_time_sec=elapsed,
        objective_value=best_obj,
        fidelity_residual=residual,
        lam=float(lam),
        metadata={
            "n_features": n, "pca_rank": r, "n_discriminants": d,
            "n_restarts": n_restarts, "best_restart": best_idx, "eps": float(eps), "restarts": restart_logs,
        },
    )
