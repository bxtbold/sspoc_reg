"""Shared utility modules: config, data, metrics, corruptions, and plotting."""

from sspoc_reg.utils.config import (
    ExperimentConfig,
    SelectionConfig,
    SplitConfig,
    load_config,
    save_resolved_config,
)
from sspoc_reg.utils.corruptions import (
    add_gaussian_noise,
    apply_patch_occlusion,
    apply_rotation,
    apply_sensor_dropout,
    apply_translation,
)
from sspoc_reg.utils.data import (
    FASHION_MNIST_LABELS,
    DatasetSplit,
    all_pixel_coords,
    coords_to_index,
    index_to_coords,
    load_dataset,
    load_fashion_mnist,
    load_mnist,
    load_sklearn_digits,
)
from sspoc_reg.utils.metrics import (
    compute_classification_metrics,
    compute_heldout_redundancy,
    compute_spatial_metrics,
)
from sspoc_reg.utils.plotting import (
    METHOD_STYLES,
    plot_accuracy_vs_budget,
    plot_robustness_curves,
)

__all__ = [
    "FASHION_MNIST_LABELS",
    "METHOD_STYLES",
    "DatasetSplit",
    "ExperimentConfig",
    "SelectionConfig",
    "SplitConfig",
    "add_gaussian_noise",
    "all_pixel_coords",
    "apply_patch_occlusion",
    "apply_rotation",
    "apply_sensor_dropout",
    "apply_translation",
    "compute_classification_metrics",
    "compute_heldout_redundancy",
    "compute_spatial_metrics",
    "coords_to_index",
    "index_to_coords",
    "load_config",
    "load_dataset",
    "load_fashion_mnist",
    "load_mnist",
    "load_sklearn_digits",
    "plot_accuracy_vs_budget",
    "plot_robustness_curves",
    "save_resolved_config",
]
