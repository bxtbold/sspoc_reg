"""Dataset loading, coordinate conventions, and zero-leakage stratified splits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import fetch_openml, load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplit:
    """Stratified train/val/test partition with image geometry metadata."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    image_shape: tuple[int, int]
    class_names: tuple[int | str, ...]
    dataset_name: str
    seed: int
    split_ratios: tuple[float, float, float] | tuple[int, int, int]
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def all_pixel_coords(image_shape: tuple[int, int]) -> np.ndarray:
    """Return C-order (row, col) coordinates for all pixels, shape (H * W, 2)."""
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape dimensions must be positive, got {image_shape}")
    rows, cols = np.unravel_index(np.arange(height * width), image_shape, order="C")
    return np.column_stack([rows, cols]).astype(np.float64)


def index_to_coords(indices: Sequence[int] | np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Map flat C-order pixel indices to (row, col) coordinates of shape (len(indices), 2)."""
    idx = np.asarray(indices, dtype=np.int64)
    n = image_shape[0] * image_shape[1]
    if idx.size > 0 and (np.any(idx < 0) or np.any(idx >= n)):
        raise ValueError(f"Pixel indices out of bounds [0, {n}): {idx}")
    rows, cols = np.unravel_index(idx, image_shape, order="C")
    return np.column_stack([rows, cols]).astype(np.int64)


def coords_to_index(coords: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Map (row, col) coordinates of shape (k, 2) to flat C-order indices."""
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"coords must have shape (k, 2), got {arr.shape}")
    height, width = image_shape
    if np.any(arr[:, 0] < 0) or np.any(arr[:, 0] >= height):
        raise ValueError(f"Row coordinates out of bounds [0, {height})")
    if np.any(arr[:, 1] < 0) or np.any(arr[:, 1] >= width):
        raise ValueError(f"Column coordinates out of bounds [0, {width})")
    return np.ravel_multi_index((arr[:, 0], arr[:, 1]), image_shape, order="C").astype(np.int64)


def _stratified_three_way_split(
    X: np.ndarray,
    y: np.ndarray,
    split: tuple[float, float, float] | tuple[int, int, int],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint stratified (train_idx, val_idx, test_idx) for ratios or exact counts."""
    if len(split) != 3 or any(isinstance(v, bool) or v <= 0 for v in split):
        raise ValueError(f"split must contain 3 positive numbers, got {split}")

    all_idx = np.arange(X.shape[0], dtype=np.int64)
    if all(v >= 1 for v in split):
        n_tr, n_va, n_te = (round(split[0]), round(split[1]), round(split[2]))
        if n_tr + n_va + n_te > X.shape[0]:
            raise ValueError(f"Split counts {split} exceed dataset size {X.shape[0]}")
        train_idx, temp_idx = train_test_split(
            all_idx, train_size=n_tr, test_size=n_va + n_te, stratify=y, random_state=seed
        )
        val_idx, test_idx = train_test_split(
            temp_idx, train_size=n_va, test_size=n_te, stratify=y[temp_idx], random_state=seed + 1
        )
    else:
        tr, va, te = float(split[0]), float(split[1]), float(split[2])
        if abs((tr + va + te) - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1.0, got {split}")
        temp_frac = va + te
        train_idx, temp_idx = train_test_split(
            all_idx, test_size=temp_frac, stratify=y, random_state=seed
        )
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=te / temp_frac, stratify=y[temp_idx], random_state=seed + 1
        )
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def _build_dataset_split(
    X_all: np.ndarray,
    y_all: np.ndarray,
    *,
    image_shape: tuple[int, int],
    dataset_name: str,
    classes: Sequence[int] | None,
    split: tuple[float, float, float] | tuple[int, int, int],
    seed: int,
    scale_divisor: float | None,
    max_samples: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> DatasetSplit:
    """Filter classes, remap labels to 0..c-1, optionally subsample/scale, and split."""
    class_tuple = (
        tuple(int(c) for c in sorted(np.unique(y_all).tolist()))
        if classes is None
        else tuple(int(c) for c in classes)
    )
    if len(set(class_tuple)) != len(class_tuple):
        raise ValueError(f"Duplicate classes specified: {class_tuple}")

    mask = np.isin(y_all, class_tuple)
    X_filt, y_filt_raw = X_all[mask], y_all[mask]
    if X_filt.shape[0] == 0:
        raise ValueError(f"No samples found in {dataset_name} for classes {class_tuple}")

    label_map = {orig: idx for idx, orig in enumerate(class_tuple)}
    y_filt = np.array([label_map[int(v)] for v in y_filt_raw], dtype=np.int64)

    if max_samples is not None and X_filt.shape[0] > max_samples:
        X_filt, _, y_filt, _ = train_test_split(
            X_filt, y_filt, train_size=int(max_samples), stratify=y_filt, random_state=seed
        )
    if scale_divisor is not None:
        X_filt = X_filt / scale_divisor

    train_idx, val_idx, test_idx = _stratified_three_way_split(X_filt, y_filt, split, seed)
    metadata: dict[str, Any] = {
        "scale_unit": scale_divisor is not None,
        "n_total_filtered": int(X_filt.shape[0]),
        **(extra_metadata or {}),
    }
    return DatasetSplit(
        X_train=X_filt[train_idx].copy(), y_train=y_filt[train_idx].copy(),
        X_val=X_filt[val_idx].copy(), y_val=y_filt[val_idx].copy(),
        X_test=X_filt[test_idx].copy(), y_test=y_filt[test_idx].copy(),
        image_shape=image_shape, class_names=class_tuple, dataset_name=dataset_name,
        seed=seed, split_ratios=split, train_indices=train_idx,
        val_indices=val_idx, test_indices=test_idx, metadata=metadata,
    )


FASHION_MNIST_LABELS: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def _load_openml_28x28(
    openml_name: str,
    dataset_name: str,
    *,
    classes: Sequence[int] | None,
    split: tuple[float, float, float] | tuple[int, int, int],
    seed: int,
    scale_unit: bool,
    max_samples: int | None,
    cache_dir: str | Path,
) -> DatasetSplit:
    """Load a 28x28 OpenML image dataset from local cache with stratified 3-way split."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    raw = fetch_openml(
        openml_name, version=1, as_frame=False, parser="liac-arff", data_home=str(cache_path)
    )
    return _build_dataset_split(
        np.asarray(raw.data, dtype=np.float64),
        np.asarray(raw.target, dtype=np.int64),
        image_shape=(28, 28),
        dataset_name=dataset_name,
        classes=classes,
        split=split,
        seed=seed,
        scale_divisor=255.0 if scale_unit else None,
        max_samples=max_samples,
        extra_metadata={"max_samples": max_samples},
    )


def load_mnist(
    classes: Sequence[int] | None = tuple(range(10)),
    split: tuple[float, float, float] | tuple[int, int, int] = (6000, 2000, 2000),
    seed: int = 42,
    scale_unit: bool = True,
    max_samples: int | None = None,
    cache_dir: str | Path = "data_cache",
) -> DatasetSplit:
    """Load MNIST (28x28, 784 pixels) from OpenML cache with stratified 3-way split."""
    return _load_openml_28x28(
        "mnist_784", "mnist", classes=classes, split=split, seed=seed,
        scale_unit=scale_unit, max_samples=max_samples, cache_dir=cache_dir,
    )


def load_fashion_mnist(
    classes: Sequence[int] | None = tuple(range(10)),
    split: tuple[float, float, float] | tuple[int, int, int] = (6000, 2000, 2000),
    seed: int = 42,
    scale_unit: bool = True,
    max_samples: int | None = None,
    cache_dir: str | Path = "data_cache",
) -> DatasetSplit:
    """Load Fashion-MNIST (28x28, 784 pixels) from OpenML cache with stratified 3-way split."""
    return _load_openml_28x28(
        "Fashion-MNIST", "fashion_mnist", classes=classes, split=split, seed=seed,
        scale_unit=scale_unit, max_samples=max_samples, cache_dir=cache_dir,
    )


def load_sklearn_digits(
    classes: Sequence[int] | None = (0, 1),
    split: tuple[float, float, float] | tuple[int, int, int] = (0.6, 0.2, 0.2),
    seed: int = 42,
    scale_unit: bool = True,
) -> DatasetSplit:
    """Load sklearn Digits (8x8, 64 pixels) as a fast stratified test fixture."""
    digits = load_digits()
    return _build_dataset_split(
        digits.data.astype(np.float64),
        digits.target.astype(np.int64),
        image_shape=(8, 8),
        dataset_name="sklearn_digits",
        classes=classes,
        split=split,
        seed=seed,
        scale_divisor=16.0 if scale_unit else None,
    )


def load_dataset(
    dataset: str,
    classes: Sequence[int] | None = None,
    split: tuple[float, float, float] | tuple[int, int, int] = (0.6, 0.2, 0.2),
    seed: int = 42,
    scale_unit: bool = True,
    max_samples: int | None = None,
    cache_dir: str | Path = "data_cache",
) -> DatasetSplit:
    """Dispatch dataset loading by name ('mnist', 'fashion_mnist', or 'sklearn_digits')."""
    if dataset == "mnist":
        return load_mnist(
            classes=classes, split=split, seed=seed, scale_unit=scale_unit,
            max_samples=max_samples, cache_dir=cache_dir,
        )
    if dataset == "fashion_mnist":
        return load_fashion_mnist(
            classes=classes, split=split, seed=seed, scale_unit=scale_unit,
            max_samples=max_samples, cache_dir=cache_dir,
        )
    if dataset == "sklearn_digits":
        return load_sklearn_digits(classes=classes, split=split, seed=seed, scale_unit=scale_unit)
    raise ValueError(
        f"Unsupported dataset={dataset!r}. Expected 'mnist', 'fashion_mnist', or 'sklearn_digits'."
    )
