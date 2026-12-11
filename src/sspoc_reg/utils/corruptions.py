"""Deterministic test-time corruptions and distribution-shift operators."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import rotate, shift


def add_gaussian_noise(
    X: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add i.i.d. zero-mean Gaussian measurement noise with std `sigma`."""
    if sigma < 0.0 or not np.isfinite(sigma):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma}")
    arr = np.asarray(X, dtype=np.float64)
    if sigma == 0.0:
        return arr.copy()
    return arr + rng.normal(0.0, sigma, size=arr.shape)


def apply_sensor_dropout(
    X_subset: np.ndarray,
    drop_prob: float,
    fill_values: float | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Drop each selected measurement independently with probability `drop_prob`."""
    if not (0.0 <= drop_prob <= 1.0):
        raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}")
    arr = np.asarray(X_subset, dtype=np.float64)
    if drop_prob == 0.0:
        return arr.copy()
    out = arr.copy()
    mask = rng.random(size=arr.shape) < drop_prob
    fill_arr = np.broadcast_to(np.asarray(fill_values, dtype=np.float64), arr.shape)
    out[mask] = fill_arr[mask]
    return out


def apply_patch_occlusion(
    X: np.ndarray,
    image_shape: tuple[int, int],
    patch_size: int,
    rng: np.random.Generator,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Zero out (or fill) a random contiguous `patch_size x patch_size` square per image."""
    h, w = image_shape
    if patch_size < 0 or patch_size > min(h, w):
        raise ValueError(f"patch_size must be in [0, {min(h, w)}], got {patch_size}")
    arr = np.asarray(X, dtype=np.float64)
    if patch_size == 0:
        return arr.copy()

    m = arr.shape[0]
    imgs = arr.reshape((m, h, w), order="C").copy()
    r_starts = rng.integers(0, h - patch_size + 1, size=m)
    c_starts = rng.integers(0, w - patch_size + 1, size=m)
    for i in range(m):
        r0, c0 = int(r_starts[i]), int(c_starts[i])
        imgs[i, r0 : r0 + patch_size, c0 : c0 + patch_size] = fill_value
    return imgs.reshape((m, h * w), order="C")


def apply_translation(
    X: np.ndarray,
    image_shape: tuple[int, int],
    shift_px: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply random uniform 2D translation in [-shift_px, shift_px] per image."""
    if shift_px < 0.0 or not np.isfinite(shift_px):
        raise ValueError(f"shift_px must be finite and >= 0, got {shift_px}")
    arr = np.asarray(X, dtype=np.float64)
    if shift_px == 0.0:
        return arr.copy()

    h, w = image_shape
    m = arr.shape[0]
    imgs = arr.reshape((m, h, w), order="C")
    out = np.empty_like(imgs)
    shifts = rng.uniform(-shift_px, shift_px, size=(m, 2))
    for i in range(m):
        out[i] = shift(
            imgs[i],
            shift=(float(shifts[i, 0]), float(shifts[i, 1])),
            order=1,
            mode="constant",
            cval=0.0,
        )
    return out.reshape((m, h * w), order="C")


def apply_rotation(
    X: np.ndarray,
    image_shape: tuple[int, int],
    max_angle_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply random uniform in-plane rotation in [-max_angle_deg, max_angle_deg] per image."""
    if max_angle_deg < 0.0 or not np.isfinite(max_angle_deg):
        raise ValueError(f"max_angle_deg must be finite and >= 0, got {max_angle_deg}")
    arr = np.asarray(X, dtype=np.float64)
    if max_angle_deg == 0.0:
        return arr.copy()

    h, w = image_shape
    m = arr.shape[0]
    imgs = arr.reshape((m, h, w), order="C")
    out = np.empty_like(imgs)
    angles = rng.uniform(-max_angle_deg, max_angle_deg, size=m)
    for i in range(m):
        out[i] = rotate(
            imgs[i],
            angle=float(angles[i]),
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0,
        )
    return out.reshape((m, h * w), order="C")
