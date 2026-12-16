"""Safety-first segmentation metrics and steering decision confusion matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from floor_seg.config import SteeringConfig
from floor_seg.steering import ACTION_4CLASSES, compute_steering_from_mask


@dataclass
class SegmentationSummary:
    floor_iou: float
    dice_f1: float
    pixel_accuracy: float
    lower_roi_iou: float
    lower_roi_precision: float
    lower_roi_false_safe_rate: float
    decision_accuracy: float
    confusion_matrix: np.ndarray  # [4, 4] rows=true, cols=pred in ACTION_4CLASSES order
    num_samples: int

    def composite_score(self) -> float:
        """Balanced model selection metric combining Floor IoU, Lower-ROI Precision, and Steering Accuracy."""
        return (
            0.45 * self.floor_iou
            + 0.30 * self.lower_roi_precision
            + 0.25 * self.decision_accuracy
        )


class SafetyMetricsAccumulator:
    """Accumulates pixel-level segmentation metrics and 4-class steering decision accuracy."""

    def __init__(
        self,
        steering_cfg: SteeringConfig | None = None,
    ) -> None:
        self.steering_cfg = steering_cfg or SteeringConfig()
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.roi_tp = 0
        self.roi_fp = 0
        self.roi_fn = 0
        self.roi_tn = 0
        self.num_samples = 0
        self.confusion = np.zeros((len(ACTION_4CLASSES), len(ACTION_4CLASSES)), dtype=np.int64)
        self._class_to_idx = {name: i for i, name in enumerate(ACTION_4CLASSES)}

    def update(self, probs_batch: np.ndarray, targets_batch: np.ndarray) -> None:
        """Update with batch arrays of shape [B, 1, H, W] or [B, H, W]."""
        if probs_batch.ndim == 4:
            probs_batch = probs_batch[:, 0, :, :]
        if targets_batch.ndim == 4:
            targets_batch = targets_batch[:, 0, :, :]

        thresh = self.steering_cfg.floor_prob_threshold
        roi_ratio = self.steering_cfg.roi_top_ratio

        for prob_map, tgt_map in zip(probs_batch, targets_batch):
            pred = prob_map >= thresh
            tgt = tgt_map >= 0.5

            self.tp += int(np.logical_and(pred, tgt).sum())
            self.fp += int(np.logical_and(pred, ~tgt).sum())
            self.fn += int(np.logical_and(~pred, tgt).sum())
            self.tn += int(np.logical_and(~pred, ~tgt).sum())

            h = pred.shape[0]
            y0 = int(round(h * roi_ratio))
            pred_roi = pred[y0:, :]
            tgt_roi = tgt[y0:, :]
            self.roi_tp += int(np.logical_and(pred_roi, tgt_roi).sum())
            self.roi_fp += int(np.logical_and(pred_roi, ~tgt_roi).sum())
            self.roi_fn += int(np.logical_and(~pred_roi, tgt_roi).sum())
            self.roi_tn += int(np.logical_and(~pred_roi, ~tgt_roi).sum())

            pred_dec = compute_steering_from_mask(prob_map, self.steering_cfg)
            tgt_dec = compute_steering_from_mask(tgt.astype(np.float32), self.steering_cfg)
            ti = self._class_to_idx[tgt_dec.action_4class]
            pi = self._class_to_idx[pred_dec.action_4class]
            self.confusion[ti, pi] += 1
            self.num_samples += 1

    def compute(self) -> SegmentationSummary:
        eps = 1e-8
        floor_iou = self.tp / (self.tp + self.fp + self.fn + eps)
        dice_f1 = (2.0 * self.tp) / (2.0 * self.tp + self.fp + self.fn + eps)
        total = self.tp + self.fp + self.fn + self.tn + eps
        pixel_accuracy = (self.tp + self.tn) / total

        lower_roi_iou = self.roi_tp / (self.roi_tp + self.roi_fp + self.roi_fn + eps)
        lower_roi_precision = self.roi_tp / (self.roi_tp + self.roi_fp + eps)
        # False-Safe Rate: fraction of TRUE obstacle pixels in lower ROI falsely marked as floor
        lower_roi_fsr = self.roi_fp / (self.roi_fp + self.roi_tn + eps)

        total_dec = int(self.confusion.sum())
        decision_accuracy = (
            float(np.trace(self.confusion)) / total_dec if total_dec > 0 else 0.0
        )

        return SegmentationSummary(
            floor_iou=float(floor_iou),
            dice_f1=float(dice_f1),
            pixel_accuracy=float(pixel_accuracy),
            lower_roi_iou=float(lower_roi_iou),
            lower_roi_precision=float(lower_roi_precision),
            lower_roi_false_safe_rate=float(lower_roi_fsr),
            decision_accuracy=float(decision_accuracy),
            confusion_matrix=self.confusion.copy(),
            num_samples=self.num_samples,
        )
