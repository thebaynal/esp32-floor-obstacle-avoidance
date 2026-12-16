"""Dataset loading, shared preprocessing, and ESP32-CAM domain augmentations."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from floor_seg.config import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    mask_path: Path
    session: str


def preprocess_bgr_to_tensor(
    bgr: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Deterministic BGR -> NCHW float32 ImageNet-normalized array.

    Shared identically across training validation, evaluation, and ONNX live inference
    to guarantee zero train/serve preprocessing skew.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)

    arr = rgb.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)


def build_train_transforms(width: int, height: int) -> A.Compose:
    """ESP32-CAM domain-degradation augmentations for phone/robot indoor images."""
    return A.Compose(
        [
            A.Resize(height=height, width=width, interpolation=cv2.INTER_AREA),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.90, 1.10),
                translate_percent=(-0.05, 0.05),
                rotate=(-6, 6),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            ),
            # Simulate ESP32-CAM OV2640 JPEG artifacts & camera vibration
            A.ImageCompression(quality_range=(15, 65), p=0.6),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.35,
            ),
            # Simulate auto-exposure shifts, tile glare, and dark indoor shadows
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.25, hue=0.05, p=0.4),
            A.RandomShadow(
                shadow_roi=(0.0, 0.35, 1.0, 1.0),
                num_shadows_limit=(1, 2),
                shadow_dimension=5,
                p=0.35,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_val_transforms(width: int, height: int) -> A.Compose:
    """Deterministic resize + ImageNet normalization for val/test evaluation."""
    return A.Compose(
        [
            A.Resize(height=height, width=width, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_split_csv(csv_path: str | Path) -> list[SampleRecord]:
    """Load sample records from a CSV with columns: image_path,mask_path,session."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    records: list[SampleRecord] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            img_p = Path(row["image_path"])
            mask_p = Path(row["mask_path"])
            records.append(
                SampleRecord(
                    image_path=img_p,
                    mask_path=mask_p,
                    session=row.get("session", "unknown"),
                )
            )
    if not records:
        raise ValueError(f"Split CSV is empty: {path}")
    return records


class FloorSegDataset(Dataset):
    """PyTorch Dataset returning RGB normalized images [3, H, W] and binary floor masks [1, H, W]."""

    def __init__(
        self,
        records: list[SampleRecord],
        width: int = 384,
        height: int = 288,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.width = width
        self.height = height
        self.transforms = (
            build_train_transforms(width, height)
            if augment
            else build_val_transforms(width, height)
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, object]:
        rec = self.records[idx]
        bgr = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {rec.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask_raw = cv2.imread(str(rec.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_raw is None:
            raise FileNotFoundError(f"Failed to read mask: {rec.mask_path}")
        if mask_raw.shape[:2] != rgb.shape[:2]:
            mask_raw = cv2.resize(
                mask_raw, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        mask_bin = (mask_raw >= 128).astype(np.uint8)

        transformed = self.transforms(image=rgb, mask=mask_bin)
        img_chw = np.transpose(transformed["image"], (2, 0, 1)).astype(np.float32)
        mask_1hw = transformed["mask"][None, ...].astype(np.float32)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(img_chw)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_1hw)),
            "image_path": str(rec.image_path),
            "mask_path": str(rec.mask_path),
            "session": rec.session,
        }
