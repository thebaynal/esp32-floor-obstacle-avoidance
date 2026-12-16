"""Safety-weighted BCE + Dice loss emphasizing close-range obstacles."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SafetyFloorLoss(nn.Module):
    """Combines spatially weighted BCEWithLogitsLoss and Soft Dice Loss.

    Key robotics safety properties:
    - pos_weight < 1.0 penalizes False-Safe errors (obstacle predicted as floor) harder
      than False-Obstacle errors (floor predicted as obstacle).
    - bottom_roi_weight > 1.0 emphasizes the lower half of the frame where imminent
      collisions occur.
    """

    def __init__(
        self,
        bce_weight: float = 0.6,
        dice_weight: float = 0.4,
        pos_weight: float = 0.75,
        bottom_roi_weight: float = 1.5,
        roi_top_ratio: float = 0.50,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.pos_weight = float(pos_weight)
        self.bottom_roi_weight = float(bottom_roi_weight)
        self.roi_top_ratio = float(roi_top_ratio)
        self.smooth = float(smooth)

    def _spatial_weights(self, height: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        w = torch.ones((1, 1, height, 1), device=device, dtype=dtype)
        split_row = int(height * self.roi_top_ratio)
        w[:, :, split_row:, :] = self.bottom_roi_weight
        return w

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss on logits [B, 1, H, W] and binary targets [B, 1, H, W]."""
        targets = targets.to(dtype=logits.dtype)
        h = logits.shape[-2]
        spatial_w = self._spatial_weights(h, logits.device, logits.dtype)

        pos_w = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce_map = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_w, reduction="none"
        )
        bce_loss = (bce_map * spatial_w).sum() / (spatial_w.sum() * logits.shape[0] * logits.shape[-1])

        probs = torch.sigmoid(logits)
        # Spatially weighted soft Dice (linear spatial_w in both numerator & denominator -> strictly in [0, 1])
        dims = (1, 2, 3)
        intersection = (spatial_w * probs * targets).sum(dim=dims)
        denom = (spatial_w * (probs + targets)).sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (denom + self.smooth)).mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
