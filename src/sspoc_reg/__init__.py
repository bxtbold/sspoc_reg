"""Regularized Sparse Sensor Placement Optimization for Classification (SSPOC)."""

from sspoc_reg.estimator import SSPOC
from sspoc_reg.lda import LDAResult, fit_lda
from sspoc_reg.pca import PCABasis, fit_pca, project, reconstruct
from sspoc_reg.selection import SelectionResult, select_random_k, select_top_k
from sspoc_reg.sspoc import SSPOCSolution, solve_sspoc
from sspoc_reg.utils.config import ExperimentConfig, load_config
from sspoc_reg.utils.data import (
    FASHION_MNIST_LABELS,
    DatasetSplit,
    load_fashion_mnist,
    load_mnist,
)

__all__ = [
    "FASHION_MNIST_LABELS",
    "SSPOC",
    "DatasetSplit",
    "ExperimentConfig",
    "LDAResult",
    "PCABasis",
    "SSPOCSolution",
    "SelectionResult",
    "fit_lda",
    "fit_pca",
    "load_config",
    "load_fashion_mnist",
    "load_mnist",
    "project",
    "reconstruct",
    "select_random_k",
    "select_top_k",
    "solve_sspoc",
]
