"""Configuration dataclasses, YAML loading, validation, and serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SplitConfig:
    """Stratified train/val/test split ratios or exact integer counts."""

    train: float | int = 6000
    val: float | int = 2000
    test: float | int = 2000

    @property
    def is_counts(self) -> bool:
        return all(v >= 1 for v in (self.train, self.val, self.test))

    def __post_init__(self) -> None:
        vals = (self.train, self.val, self.test)
        if any(isinstance(v, bool) or v <= 0 for v in vals):
            raise ValueError(f"Split values must be positive numbers, got {self}")
        if self.is_counts:
            if any(abs(v - round(v)) > 1e-9 for v in vals):
                raise ValueError(f"Count-based splits must be integers, got {self}")
        elif abs(float(self.train) + float(self.val) + float(self.test) - 1.0) > 1e-6:
            raise ValueError(f"Fractional split ratios must sum to 1.0, got {self}")

    def as_tuple(self) -> tuple[float, float, float] | tuple[int, int, int]:
        if self.is_counts:
            return (round(self.train), round(self.val), round(self.test))
        return (float(self.train), float(self.val), float(self.test))


@dataclass(frozen=True)
class SelectionConfig:
    """Sensor selection solver and support-extraction configuration."""

    baseline_solver: str = "equality_l1"  # "equality_l1" | "relaxed_l1"
    refit_on_support: bool = True
    relaxed_lambda: float = 5e-3
    support_threshold: float = 1e-6
    lda_shrinkage: float = 1e-4

    def __post_init__(self) -> None:
        if self.baseline_solver not in {"equality_l1", "relaxed_l1"}:
            raise ValueError(f"Unknown baseline_solver={self.baseline_solver!r}")
        if self.relaxed_lambda < 0.0 or self.support_threshold < 0.0:
            raise ValueError("relaxed_lambda and support_threshold must be >= 0")
        if not (0.0 <= self.lda_shrinkage <= 1.0):
            raise ValueError(f"lda_shrinkage must be in [0, 1], got {self.lda_shrinkage}")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "mnist10"
    dataset: str = "mnist"
    classes: tuple[int, ...] | None = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    seeds: tuple[int, ...] = (42, 0, 1, 2, 3)
    split: SplitConfig = field(default_factory=SplitConfig)
    scale_unit: bool = True
    max_samples: int | None = None
    data_cache_dir: str = "data_cache"
    pca_rank: int = 20
    sensor_budgets: tuple[int, ...] = (10, 20, 40, 80)
    n_random_draws: int = 5
    classifier: str = "lda"
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    methods: tuple[dict[str, Any], ...] = ()
    robustness: dict[str, Any] = field(default_factory=dict)
    output_dir: str = "outputs/mnist10_report/benchmark"

    def __post_init__(self) -> None:
        if self.classes is not None and len(self.classes) < 2:
            raise ValueError(f"At least 2 classes required, got {self.classes}")
        if not self.seeds or self.pca_rank < 1 or self.n_random_draws < 1:
            raise ValueError("seeds must be non-empty; pca_rank and n_random_draws must be >= 1")
        if not self.sensor_budgets or any(k < 1 for k in self.sensor_budgets):
            raise ValueError(f"sensor_budgets must contain positive integers, got {self.sensor_budgets}")
        if self.max_samples is not None and self.max_samples < 10:
            raise ValueError(f"max_samples must be >= 10, got {self.max_samples}")

    def to_dict(self) -> dict[str, Any]:
        """Convert config to a plain YAML/JSON-serializable dict."""
        raw = asdict(self)
        raw["classes"] = list(self.classes) if self.classes is not None else None
        raw["seeds"] = list(self.seeds)
        raw["sensor_budgets"] = list(self.sensor_budgets)
        raw["methods"] = list(raw["methods"])
        return raw


def _parse_split_val(val: Any, default: float) -> float | int:
    if val is None:
        return default
    if isinstance(val, bool):
        raise TypeError(f"Split value cannot be boolean: {val!r}")
    if isinstance(val, int):
        return val
    fval = float(val)
    return round(fval) if fval >= 1.0 and abs(fval - round(fval)) < 1e-9 else fval


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    d = ExperimentConfig()
    seeds = (
        (int(raw["seed"]),)
        if "seed" in raw and "seeds" not in raw
        else tuple(int(s) for s in raw.get("seeds", d.seeds))
    )
    classes_raw = raw.get("classes", d.classes)
    classes = None if classes_raw is None else tuple(int(c) for c in classes_raw)

    sp = raw.get("split") or {}
    split_cfg = SplitConfig(
        train=_parse_split_val(sp.get("train"), d.split.train),
        val=_parse_split_val(sp.get("val"), d.split.val),
        test=_parse_split_val(sp.get("test"), d.split.test),
    )
    sl, sd = raw.get("selection") or {}, d.selection
    sel_cfg = SelectionConfig(
        baseline_solver=str(sl.get("baseline_solver", sd.baseline_solver)),
        refit_on_support=bool(sl.get("refit_on_support", sd.refit_on_support)),
        relaxed_lambda=float(sl.get("relaxed_lambda", sd.relaxed_lambda)),
        support_threshold=float(sl.get("support_threshold", sd.support_threshold)),
        lda_shrinkage=float(sl.get("lda_shrinkage", sd.lda_shrinkage)),
    )
    max_s = raw.get("max_samples")
    return ExperimentConfig(
        name=str(raw.get("name", config_path.stem)),
        dataset=str(raw.get("dataset", d.dataset)),
        classes=classes,
        seeds=seeds,
        split=split_cfg,
        scale_unit=bool(raw.get("scale_unit", d.scale_unit)),
        max_samples=int(max_s) if max_s is not None else None,
        data_cache_dir=str(raw.get("data_cache_dir", d.data_cache_dir)),
        pca_rank=int(raw.get("pca_rank", d.pca_rank)),
        sensor_budgets=tuple(int(k) for k in raw.get("sensor_budgets", d.sensor_budgets)),
        n_random_draws=int(raw.get("n_random_draws", d.n_random_draws)),
        classifier=str(raw.get("classifier", d.classifier)),
        selection=sel_cfg,
        methods=tuple(dict(m) for m in (raw.get("methods") or [])),
        robustness=dict(raw.get("robustness") or {}),
        output_dir=str(raw.get("output_dir", f"outputs/{config_path.stem}")),
    )


def save_resolved_config(config: ExperimentConfig, path: str | Path) -> Path:
    """Persist resolved configuration to YAML for full reproducibility."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)
    return out_path
