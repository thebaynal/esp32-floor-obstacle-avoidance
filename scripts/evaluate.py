#!/usr/bin/env python3
"""Evaluate fine-tuned model (and optional Before-vs-After zero-shot baseline) on unseen test room.

Outputs:
  - Console Before-vs-After metrics table (Floor IoU, Dice/F1, Lower-ROI FSR, Steering Accuracy)
  - metrics.json
  - steering_confusion_matrix.png (4x4 confusion matrix for FORWARD/VEER_LEFT/VEER_RIGHT/STOP)
  - worst_errors_grid.png (Original | Ground Truth | Prediction | Red=Dangerous Miss / Yellow=Safe Caution)

Example:
    python scripts/evaluate.py --checkpoint runs/segformer_b0_indoor_floor/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")  # Safe on headless HPC SSH servers without breaking Jupyter inline plots
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from floor_seg.config import ProjectConfig, load_config
from floor_seg.dataset import FloorSegDataset, load_split_csv
from floor_seg.metrics import SafetyMetricsAccumulator, SegmentationSummary
from floor_seg.pretrained import BinaryFloorSegFormer
from floor_seg.steering import ACTION_4CLASSES


def load_model_from_checkpoint(
    ckpt_path: Path, device: torch.device
) -> tuple[BinaryFloorSegFormer, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt.get("offline_test_model", False):
        model = BinaryFloorSegFormer.from_config_for_testing(
            floor_class_ids=ckpt.get("floor_class_ids")
        )
    else:
        model = BinaryFloorSegFormer.from_pretrained(
            pretrained_id=ckpt["pretrained_id"],
        )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def run_eval_pass(
    model: BinaryFloorSegFormer,
    loader: DataLoader,
    device: torch.device,
    cfg: ProjectConfig,
    collect_samples: bool = False,
) -> tuple[SegmentationSummary, list[dict]]:
    acc = SafetyMetricsAccumulator(steering_cfg=cfg.steering)
    samples: list[dict] = []

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        probs = torch.sigmoid(model(images)).float().cpu().numpy()
        targets = masks.float().cpu().numpy()
        acc.update(probs, targets)

        if collect_samples:
            thresh = cfg.steering.floor_prob_threshold
            roi_ratio = cfg.steering.roi_top_ratio
            for i in range(probs.shape[0]):
                p = probs[i, 0]
                t = targets[i, 0] >= 0.5
                pred = p >= thresh
                y0 = int(round(p.shape[0] * roi_ratio))
                # Count dangerous false-safe pixels in lower ROI
                fp_roi = int(np.logical_and(pred[y0:], ~t[y0:]).sum())
                obs_roi = max(1, int((~t[y0:]).sum()))
                fsr = fp_roi / obs_roi
                samples.append(
                    {
                        "image_path": batch["image_path"][i],
                        "prob": p,
                        "target": t,
                        "fsr": fsr,
                        "fp_roi": fp_roi,
                    }
                )

    return acc.compute(), samples


def save_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set_xticks(range(len(ACTION_4CLASSES)))
    ax.set_yticks(range(len(ACTION_4CLASSES)))
    ax.set_xticklabels(ACTION_4CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(ACTION_4CLASSES)
    ax.set_xlabel("Predicted Action")
    ax.set_ylabel("Ground-Truth Action")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_worst_errors_grid(
    samples: list[dict],
    out_path: Path,
    prob_threshold: float,
    max_rows: int = 8,
) -> None:
    """Save 4-panel visual error audit: Original | Ground Truth | Prediction | Error Map."""
    if not samples:
        return
    ranked = sorted(samples, key=lambda s: (s["fsr"], s["fp_roi"]), reverse=True)[:max_rows]
    rows = len(ranked)
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3.2 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Original Frame",
        "Ground Truth (Green=Floor)",
        "Prediction (Green=Floor)",
        "Error Map (Red=Missed Obstacle, Yellow=Safe Caution)",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=10, fontweight="bold")

    for r, item in enumerate(ranked):
        bgr = cv2.imread(item["image_path"], cv2.IMREAD_COLOR)
        h, w = item["target"].shape
        if bgr is None:
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(cv2.resize(bgr, (w, h)), cv2.COLOR_BGR2RGB)

        gt = item["target"]
        pred = item["prob"] >= prob_threshold

        gt_vis = rgb.copy()
        gt_overlay = np.zeros_like(rgb)
        gt_overlay[gt] = (40, 210, 40)
        gt_overlay[~gt] = (210, 40, 40)
        gt_vis = cv2.addWeighted(gt_vis, 0.60, gt_overlay, 0.40, 0)

        pr_vis = rgb.copy()
        pr_overlay = np.zeros_like(rgb)
        pr_overlay[pred] = (40, 210, 40)
        pr_overlay[~pred] = (210, 40, 40)
        pr_vis = cv2.addWeighted(pr_vis, 0.60, pr_overlay, 0.40, 0)

        err_vis = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
        tp = np.logical_and(pred, gt)
        fp = np.logical_and(pred, ~gt)  # Dangerous: obstacle called floor -> RED
        fn = np.logical_and(~pred, gt)  # Safe caution: floor called obstacle -> YELLOW
        err_vis[tp] = (40, 170, 40)
        err_vis[fn] = (230, 200, 30)
        err_vis[fp] = (255, 25, 25)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{Path(item['image_path']).name}\nFSR={item['fsr']*100:.1f}%", fontsize=8)
        axes[r, 1].imshow(gt_vis)
        axes[r, 2].imshow(pr_vis)
        axes[r, 3].imshow(err_vis)

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def summary_to_dict(s: SegmentationSummary) -> dict:
    return {
        "num_samples": s.num_samples,
        "floor_iou": round(s.floor_iou, 5),
        "dice_f1": round(s.dice_f1, 5),
        "pixel_accuracy": round(s.pixel_accuracy, 5),
        "lower_roi_iou": round(s.lower_roi_iou, 5),
        "lower_roi_precision": round(s.lower_roi_precision, 5),
        "lower_roi_false_safe_rate": round(s.lower_roi_false_safe_rate, 5),
        "decision_accuracy": round(s.decision_accuracy, 5),
        "composite_score": round(s.composite_score(), 5),
        "confusion_matrix": s.confusion_matrix.tolist(),
        "action_labels": list(ACTION_4CLASSES),
    }


def print_comparison_table(
    finetuned: SegmentationSummary, baseline: SegmentationSummary | None
) -> None:
    rows = [
        ("Floor IoU", "floor_iou", True),
        ("Dice / F1", "dice_f1", True),
        ("Pixel Accuracy", "pixel_accuracy", True),
        ("Lower-ROI IoU", "lower_roi_iou", True),
        ("Lower-ROI Precision", "lower_roi_precision", True),
        ("Lower-ROI False-Safe Rate (lower=safer)", "lower_roi_false_safe_rate", False),
        ("Steering Decision Accuracy", "decision_accuracy", True),
    ]
    print("\n================ EVALUATION REPORT ================")
    if baseline is None:
        print(f"{'Metric':42s} | {'Fine-Tuned':>10s}")
        print("-" * 56)
        for label, attr, _ in rows:
            val = getattr(finetuned, attr) * 100.0
            print(f"{label:42s} | {val:9.2f}%")
    else:
        print(f"{'Metric':42s} | {'Zero-Shot':>10s} | {'Fine-Tuned':>10s} | {'Delta':>9s}")
        print("-" * 80)
        for label, attr, higher_better in rows:
            b = getattr(baseline, attr) * 100.0
            f = getattr(finetuned, attr) * 100.0
            delta = f - b
            sign = "+" if delta >= 0 else ""
            good = (delta >= 0) if higher_better else (delta <= 0)
            tag = "OK" if good else "!"
            print(f"{label:42s} | {b:9.2f}% | {f:9.2f}% | {sign}{delta:6.2f}% {tag}")
    print("===================================================\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned SegFormer vs zero-shot baseline.")
    parser.add_argument("--config", default=Path("configs/finetune_pretrained.yaml"), type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to fine-tuned best.pt")
    parser.add_argument("--test-csv", default=None, type=str, help="Override test CSV path")
    parser.add_argument("--output-dir", default=None, type=Path, help="Where to save plots and metrics.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--no-compare-zero-shot",
        action="store_true",
        help="Skip evaluating the un-tuned pretrained baseline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    test_csv = args.test_csv or cfg.data.test_csv
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    out_dir = args.output_dir or (args.checkpoint.parent / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    ft_model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    in_w = int(ckpt.get("input_width", cfg.model.input_width))
    in_h = int(ckpt.get("input_height", cfg.model.input_height))

    records = load_split_csv(test_csv)
    ds = FloorSegDataset(records, width=in_w, height=in_h, augment=False)
    loader = DataLoader(ds, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)

    ft_summary, ft_samples = run_eval_pass(ft_model, loader, device, cfg, collect_samples=True)

    base_summary: SegmentationSummary | None = None
    if not args.no_compare_zero_shot and not ckpt.get("offline_test_model", False):
        print(f"Evaluating zero-shot baseline: {cfg.model.pretrained_id}...")
        base_model = BinaryFloorSegFormer.from_pretrained(
            pretrained_id=cfg.model.pretrained_id,
            floor_keywords=cfg.model.floor_label_keywords,
        ).to(device)
        base_model.eval()
        base_summary, _ = run_eval_pass(base_model, loader, device, cfg, collect_samples=False)

    print_comparison_table(ft_summary, base_summary)

    report = {
        "test_csv": str(test_csv),
        "checkpoint": str(args.checkpoint),
        "finetuned": summary_to_dict(ft_summary),
        "zero_shot_baseline": summary_to_dict(base_summary) if base_summary is not None else None,
    }
    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    cm_path = out_dir / "steering_confusion_matrix.png"
    save_confusion_matrix(
        ft_summary.confusion_matrix,
        cm_path,
        title=f"Steering Confusion Matrix (Acc={ft_summary.decision_accuracy*100:.1f}%)",
    )

    grid_path = out_dir / "worst_errors_grid.png"
    save_worst_errors_grid(ft_samples, grid_path, prob_threshold=cfg.steering.floor_prob_threshold)

    print(f"Saved report: {metrics_path}")
    print(f"Saved confusion matrix: {cm_path}")
    print(f"Saved visual error grid: {grid_path}")


if __name__ == "__main__":
    main()
