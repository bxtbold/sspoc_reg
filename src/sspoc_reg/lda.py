"""Linear Discriminant Analysis (LDA) in PCA coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


@dataclass(frozen=True)
class LDAResult:
    """Discriminant matrix W (r, d) with unit-norm columns in PCA space."""

    W: np.ndarray
    class_means: np.ndarray
    classes: np.ndarray
    shrinkage: float
    within_scatter_cond: float
    sklearn_cosine_similarity: float | None = None

    @property
    def w(self) -> np.ndarray:
        """Return binary discriminant direction w in R^r."""
        if self.W.shape[1] != 1:
            raise ValueError(f"Expected binary LDA (d=1), got W with shape {self.W.shape}")
        return self.W[:, 0]

    @property
    def n_components(self) -> int:
        return int(self.W.shape[1])


def fit_lda(
    A_train: np.ndarray,
    y_train: np.ndarray,
    shrinkage: float = 1e-4,
    cross_check_sklearn: bool = True,
) -> LDAResult:
    """Fit binary or multiclass Fisher LDA in PCA space via S_B v = lambda Sigma_{W,reg} v."""
    A = np.asarray(A_train, dtype=np.float64)
    y = np.asarray(y_train)
    if A.ndim != 2 or y.ndim != 1 or y.shape[0] != A.shape[0]:
        raise ValueError(f"Incompatible shapes: A_train {A.shape}, y_train {y.shape}")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")

    classes = np.unique(y)
    c = int(classes.size)
    if c < 2:
        raise ValueError(f"fit_lda requires at least 2 classes, got {classes.tolist()}")

    m, r = A.shape
    d = min(r, c - 1)
    mu_bar = np.mean(A, axis=0)
    class_means = np.zeros((c, r), dtype=np.float64)
    S_W = np.zeros((r, r), dtype=np.float64)
    S_B = np.zeros((r, r), dtype=np.float64)
    for k_idx, cls in enumerate(classes):
        Ak = A[y == cls]
        muk = np.mean(Ak, axis=0)
        class_means[k_idx] = muk
        centered = Ak - muk
        S_W += centered.T @ centered
        diff = muk - mu_bar
        S_B += (float(Ak.shape[0]) / float(m)) * np.outer(diff, diff)

    if c == 2 and float(np.linalg.norm(class_means[1] - class_means[0])) < 1e-12:
        raise ValueError("Class means in PCA space are indistinguishable (||mu_1 - mu_0|| ~ 0)")

    Sigma_W = S_W / float(m)
    avg_var = float(np.trace(Sigma_W)) / float(r)
    eye_r = np.eye(r, dtype=np.float64)
    Sigma_reg = eye_r if avg_var <= 0.0 else (1.0 - shrinkage) * Sigma_W + shrinkage * avg_var * eye_r

    S_B = 0.5 * (S_B + S_B.T)
    Sigma_reg = 0.5 * (Sigma_reg + Sigma_reg.T)
    cond = float(np.linalg.cond(Sigma_reg))
    Sigma_solve = Sigma_reg
    if not np.isfinite(cond) or cond > 1e12:
        Sigma_solve = Sigma_reg + 1e-10 * max(avg_var, 1.0) * eye_r
        cond = float(np.linalg.cond(Sigma_solve))
    try:
        evals, evecs = eigh(S_B, Sigma_solve)
    except np.linalg.LinAlgError:
        Sigma_solve = Sigma_reg + 1e-8 * max(avg_var, 1.0) * eye_r
        cond = float(np.linalg.cond(Sigma_solve))
        evals, evecs = eigh(S_B, Sigma_solve)

    W = evecs[:, np.argsort(evals)[::-1][:d]].copy()
    for j in range(d):
        col_norm = float(np.linalg.norm(W[:, j]))
        if col_norm > 1e-12:
            W[:, j] /= col_norm
        flip = (
            float(np.dot(W[:, j], class_means[1] - class_means[0])) < 0.0
            if c == 2
            else W[int(np.argmax(np.abs(W[:, j]))), j] < 0.0
        )
        if flip:
            W[:, j] *= -1.0

    cos_sim: float | None = None
    if cross_check_sklearn:
        sk_shrinkage: float | None = shrinkage if shrinkage > 0.0 else None
        lda_sk = LinearDiscriminantAnalysis(solver="eigen", shrinkage=sk_shrinkage).fit(A, y)
        Q1, _ = np.linalg.qr(W)
        Q2, _ = np.linalg.qr(lda_sk.scalings_[:, :d].astype(np.float64))
        svals = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
        cos_sim = float(np.clip(np.min(svals), 0.0, 1.0))

    return LDAResult(
        W=W,
        class_means=class_means,
        classes=classes,
        shrinkage=shrinkage,
        within_scatter_cond=cond,
        sklearn_cosine_similarity=cos_sim,
    )
