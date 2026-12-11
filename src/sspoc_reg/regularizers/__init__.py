"""Regularization extensions for SSPOC (spatial separation & correlation redundancy)."""

from sspoc_reg.regularizers._pairwise import solve_pairwise_lbfgs
from sspoc_reg.regularizers.information import (
    compute_train_correlation_matrix,
    solve_redundancy_pairwise_sspoc,
)
from sspoc_reg.regularizers.spatial import (
    greedy_min_distance_indices,
    pairwise_distance_matrix,
    select_min_distance_greedy,
)

__all__ = [
    "compute_train_correlation_matrix",
    "greedy_min_distance_indices",
    "pairwise_distance_matrix",
    "select_min_distance_greedy",
    "solve_pairwise_lbfgs",
    "solve_redundancy_pairwise_sspoc",
]
