"""Pre-trained ADE20K SegFormer wrapper for binary drivable-floor segmentation."""

from __future__ import annotations

import re
from typing import Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

# Classes that must ALWAYS remain obstacle (0) even if a label text looks ambiguous
FORBIDDEN_FLOOR_KEYWORDS: tuple[str, ...] = (
    "stair",
    "step",
    "escalator",
    "water",
    "river",
    "pool",
    "sea",
    "lake",
    "wall",
    "ceiling",
    "chair",
    "table",
)


def find_floor_class_ids(
    id2label: Mapping[int | str, str],
    keywords: Iterable[str] = ("floor", "rug", "carpet"),
) -> list[int]:
    """Dynamically find drivable indoor floor/rug class indices from model id2label.

    Explicitly excludes unsafe surfaces such as stairs, steps, and water.
    """
    kw_set = {k.strip().lower() for k in keywords if k.strip()}
    matched: list[int] = []

    for raw_id, raw_label in id2label.items():
        class_id = int(raw_id)
        label_lower = str(raw_label).lower()
        tokens = set(re.split(r"[^a-z0-9]+", label_lower))

        if any(bad in label_lower for bad in FORBIDDEN_FLOOR_KEYWORDS):
            continue
        if tokens & kw_set or any(kw in label_lower for kw in kw_set):
            matched.append(class_id)

    matched = sorted(set(matched))
    if not matched:
        raise ValueError(
            f"No floor class IDs matched keywords {sorted(kw_set)} in id2label={dict(id2label)}"
        )
    return matched


class BinaryFloorSegFormer(nn.Module):
    """Wraps a multi-class ADE20K SegFormer into a calibrated binary floor logit model.

    Using exact logsumexp partitioning:
        logit_floor = logsumexp(logits[floor_ids]) - logsumexp(logits[non_floor_ids])
    guarantees that sigmoid(logit_floor) == sum_{c in floor_ids} softmax(logits)_c
    at epoch 0 (zero-shot) with zero calibration loss, while remaining fully differentiable
    for end-to-end fine-tuning and clean ONNX export.
    """

    def __init__(
        self,
        segformer: SegformerForSemanticSegmentation,
        floor_class_ids: list[int],
    ) -> None:
        super().__init__()
        self.segformer = segformer
        num_labels = int(segformer.config.num_labels)
        floor_set = sorted(set(int(i) for i in floor_class_ids))
        non_floor = [i for i in range(num_labels) if i not in floor_set]
        if not floor_set or not non_floor:
            raise ValueError(
                f"Invalid floor_class_ids={floor_set} for num_labels={num_labels}"
            )

        self.floor_class_ids = floor_set
        self.register_buffer(
            "floor_idx", torch.tensor(floor_set, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "non_floor_idx", torch.tensor(non_floor, dtype=torch.long), persistent=True
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_id: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        floor_keywords: Iterable[str] = ("floor", "rug", "carpet"),
    ) -> "BinaryFloorSegFormer":
        segformer = SegformerForSemanticSegmentation.from_pretrained(pretrained_id)
        floor_ids = find_floor_class_ids(segformer.config.id2label, keywords=floor_keywords)
        return cls(segformer=segformer, floor_class_ids=floor_ids)

    @classmethod
    def from_config_for_testing(
        cls,
        num_labels: int = 8,
        floor_class_ids: list[int] | None = None,
    ) -> "BinaryFloorSegFormer":
        """Build a tiny randomly initialized SegFormer for fast offline unit tests."""
        id2label = {i: f"obj_{i}" for i in range(num_labels)}
        id2label[1] = "floor"
        id2label[2] = "rug"
        id2label[3] = "stairs"
        cfg = SegformerConfig(
            num_labels=num_labels,
            id2label=id2label,
            label2id={v: k for k, v in id2label.items()},
            depths=[1, 1, 1, 1],
            hidden_sizes=[16, 32, 48, 64],
            decoder_hidden_size=32,
            num_attention_heads=[1, 2, 2, 4],
            sr_ratios=[4, 2, 2, 1],
        )
        segformer = SegformerForSemanticSegmentation(cfg)
        ids = floor_class_ids if floor_class_ids is not None else find_floor_class_ids(id2label)
        return cls(segformer=segformer, floor_class_ids=ids)

    def set_encoder_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze the SegFormer MiT encoder for warmup fine-tuning."""
        for param in self.segformer.segformer.parameters():
            param.requires_grad = not frozen

    def parameter_groups(
        self, lr_encoder: float, lr_head: float, weight_decay: float
    ) -> list[dict[str, object]]:
        """Differential learning rates: gentle LR for pretrained encoder, higher LR for decoder."""
        encoder_params = [
            p for p in self.segformer.segformer.parameters() if p.requires_grad
        ]
        head_params = [
            p for p in self.segformer.decode_head.parameters() if p.requires_grad
        ]
        groups: list[dict[str, object]] = []
        if encoder_params:
            groups.append(
                {"params": encoder_params, "lr": lr_encoder, "weight_decay": weight_decay}
            )
        if head_params:
            groups.append(
                {"params": head_params, "lr": lr_head, "weight_decay": weight_decay}
            )
        return groups

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return upsampled binary floor logits of shape [B, 1, H, W]."""
        h, w = pixel_values.shape[-2], pixel_values.shape[-1]
        outputs = self.segformer(pixel_values=pixel_values)
        logits_multi = outputs.logits  # [B, C, H/4, W/4]

        floor_logits = torch.index_select(logits_multi, dim=1, index=self.floor_idx)
        non_floor_logits = torch.index_select(logits_multi, dim=1, index=self.non_floor_idx)

        # Numerically stable binary logit equivalent to sum_{c in floor} softmax(logits)_c
        lse_floor = torch.logsumexp(floor_logits, dim=1, keepdim=True)
        lse_non_floor = torch.logsumexp(non_floor_logits, dim=1, keepdim=True)
        binary_logit_lowres = lse_floor - lse_non_floor

        return F.interpolate(
            binary_logit_lowres,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )


class OnnxProbabilityWrapper(nn.Module):
    """Wraps BinaryFloorSegFormer to directly emit probabilities in [0, 1] for ONNX."""

    def __init__(self, model: BinaryFloorSegFormer) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(pixel_values))
