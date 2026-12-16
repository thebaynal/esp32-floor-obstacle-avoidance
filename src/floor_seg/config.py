"""Configuration schema and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class ModelConfig:
    pretrained_id: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    floor_label_keywords: list[str] = field(default_factory=lambda: ["floor", "rug", "carpet"])
    input_width: int = 384
    input_height: int = 288


@dataclass
class DataConfig:
    train_csv: str = "data/splits/train.csv"
    val_csv: str = "data/splits/val.csv"
    test_csv: str = "data/splits/test.csv"
    num_workers: int = 4


@dataclass
class TrainingConfig:
    epochs: int = 25
    warmup_freeze_epochs: int = 3
    batch_size: int = 8
    lr_head: float = 3.0e-4
    lr_encoder: float = 3.0e-5
    weight_decay: float = 1.0e-2
    mixed_precision: str = "auto"
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 8


@dataclass
class LossConfig:
    bce_weight: float = 0.6
    dice_weight: float = 0.4
    pos_weight: float = 0.75
    bottom_roi_weight: float = 1.5


@dataclass
class SteeringConfig:
    roi_top_ratio: float = 0.50
    danger_top_ratio: float = 0.82
    floor_prob_threshold: float = 0.55
    danger_stop_threshold: float = 0.35
    center_caution_threshold: float = 0.60
    kp_steer: float = 1.4
    max_throttle: float = 0.75
    min_throttle: float = 0.25
    ema_alpha: float = 0.45


@dataclass
class ProjectConfig:
    experiment_name: str = "segformer_b0_indoor_floor"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_fields = {f for f in cls.__dataclass_fields__}
    unknown = set(raw.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return ProjectConfig(
        experiment_name=raw.get("experiment_name", "segformer_b0_indoor_floor"),
        seed=int(raw.get("seed", 42)),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        steering=_merge_dataclass(SteeringConfig, raw.get("steering")),
    )
