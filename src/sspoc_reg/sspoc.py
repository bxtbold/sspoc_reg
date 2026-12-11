"""Unified convex CVXPY solver for binary (L1) and multiclass (L2,1 + L1) SSPOC."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np

DEFAULT_SOLVERS: tuple[str, ...] = ("CLARABEL", "SCS", "ECOS", "HIGHS")


@dataclass(frozen=True)
class SSPOCSolution:
    """Result of solving a continuous sparse sensor optimization problem."""

    weights: np.ndarray
    formulation: str
    solver_name: str
    status: str
    solve_time_sec: float
    objective_value: float
    fidelity_residual: float
    lam: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _solve_cvxpy_with_fallback(
    problem: cp.Problem,
    solver_order: Sequence[str],
) -> tuple[str, str, float]:
    """Solve a CVXPY problem trying installed solvers in deterministic priority order."""
    installed = set(cp.installed_solvers())
    candidates: list[str | None] = [s for s in solver_order if s in installed] or [None]
    errors: list[str] = []
    best_inaccurate: tuple[str | None, str, str, float] | None = None

    for solver_name in candidates:
        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {"verbose": False}
            if solver_name is not None:
                kwargs["solver"] = solver_name
            problem.solve(**kwargs)
            used = (
                solver_name
                or (str(problem.solver_stats.solver_name) if problem.solver_stats else "default")
            )
            elapsed, status = time.perf_counter() - t0, str(problem.status)
            if status == cp.OPTIMAL:
                return used, status, elapsed
            if status == cp.OPTIMAL_INACCURATE:
                best_inaccurate = best_inaccurate or (solver_name, used, status, elapsed)
                continue
            errors.append(f"{used}: status={status}")
        except (cp.SolverError, ValueError, RuntimeError) as exc:
            errors.append(f"{solver_name}: {type(exc).__name__}({exc})")

    if best_inaccurate is not None:
        raw_solver, used, status, elapsed = best_inaccurate
        if problem.status != cp.OPTIMAL_INACCURATE:
            t0 = time.perf_counter()
            kwargs = {"verbose": False}
            if raw_solver is not None:
                kwargs["solver"] = raw_solver
            problem.solve(**kwargs)
            elapsed, status = time.perf_counter() - t0, str(problem.status)
        return used, status, elapsed

    raise RuntimeError(f"All CVXPY solvers failed. Attempts: {'; '.join(errors)}")


def solve_sspoc(
    Psi: np.ndarray,
    W: np.ndarray,
    mode: str = "equality",
    lam: float = 1e-3,
    l1_penalty: float = 0.0,
    solver_order: Sequence[str] = DEFAULT_SOLVERS,
) -> SSPOCSolution:
    """Solve convex SSPOC for 1D binary W (r,) or 2D multiclass W (r, d).

    equality: min sum_i ||S[i, :]||_2 + l1_penalty * ||S||_1  s.t. Psi^T S == W
    relaxed : min 0.5 ||Psi^T S - W||_F^2 + lam * sum_i ||S[i, :]||_2 + l1_penalty * ||S||_1
    """
    Psi_arr = np.asarray(Psi, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    if Psi_arr.ndim != 2 or W_arr.ndim not in (1, 2) or W_arr.shape[0] != Psi_arr.shape[1]:
        raise ValueError(f"Incompatible shapes: Psi {Psi_arr.shape} vs W {W_arr.shape}")
    if W_arr.ndim == 2 and W_arr.shape[1] < 1:
        raise ValueError(f"W must have at least 1 column, got shape {W_arr.shape}")
    if not (np.all(np.isfinite(Psi_arr)) and np.all(np.isfinite(W_arr))):
        raise ValueError("Psi and W must contain finite values")
    if mode not in {"equality", "relaxed"}:
        raise ValueError(f"mode must be 'equality' or 'relaxed', got {mode!r}")
    if (mode == "relaxed" and (lam < 0.0 or not np.isfinite(lam))) or l1_penalty < 0.0 or not np.isfinite(l1_penalty):
        raise ValueError(f"lam ({lam}) and l1_penalty ({l1_penalty}) must be finite and >= 0")

    n, r = Psi_arr.shape
    is_1d = W_arr.ndim == 1
    d = 1 if is_1d else int(W_arr.shape[1])

    var = cp.Variable(n) if is_1d else cp.Variable((n, d))
    group_penalty = cp.norm1(var) if d == 1 else cp.sum(cp.norm2(var, axis=1))
    entry_l1 = l1_penalty * cp.norm1(var) if l1_penalty > 0.0 else 0.0

    if mode == "equality":
        problem = cp.Problem(cp.Minimize(group_penalty + entry_l1), [Psi_arr.T @ var == W_arr])
        used_lam: float | None = None
    else:
        fidelity = 0.5 * cp.sum_squares(Psi_arr.T @ var - W_arr)
        problem = cp.Problem(cp.Minimize(fidelity + lam * group_penalty + entry_l1))
        used_lam = float(lam)

    formulation = f"{mode}_l1" if is_1d else f"multiclass_{mode}_l21{'_l1' if l1_penalty > 0.0 else ''}"
    solver_name, status, elapsed = _solve_cvxpy_with_fallback(problem, solver_order)
    weights = (
        np.asarray(var.value, dtype=np.float64).ravel()
        if is_1d
        else np.asarray(var.value, dtype=np.float64).reshape(n, d)
    )
    entry_l1_norm = float(np.sum(np.abs(weights)))
    row_l21_norm = entry_l1_norm if is_1d else float(np.sum(np.linalg.norm(weights, axis=1)))

    return SSPOCSolution(
        weights=weights,
        formulation=formulation,
        solver_name=solver_name,
        status=status,
        solve_time_sec=elapsed,
        objective_value=float(problem.value),
        fidelity_residual=float(np.linalg.norm(Psi_arr.T @ weights - W_arr)),
        lam=used_lam,
        metadata={
            "n_features": n,
            "pca_rank": r,
            "n_discriminants": d,
            "l1_penalty": float(l1_penalty),
            "entry_l1_norm": entry_l1_norm,
            "row_l21_norm": row_l21_norm,
        },
    )
