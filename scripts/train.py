#!/usr/bin/env python3
"""Fine-tune pre-trained SegFormer-B0 for indoor floor vs. obstacle segmentation.

Works out-of-the-box on both:
  - Laptop RTX 3050 (6 GB):  python scripts/train.py --config configs/finetune_pretrained.yaml
  - HPC RTX A5000 (24 GB):   python scripts/train.py --config configs/finetune_pretrained.yaml --batch-size 32
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from floor_seg.config import ProjectConfig, load_config
from floor_seg.dataset import FloorSegDataset, load_split_csv
from floor_seg.losses import SafetyFloorLoss
from floor_seg.metrics import SafetyMetricsAccumulator, SegmentationSummary
from floor_seg.pretrained import BinaryFloorSegFormer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_amp(
    device_arg: str, mixed_precision: str
) -> tuple[torch.device, bool, torch.dtype]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    if device.type != "cuda" or mixed_precision == "off":
        return device, False, torch.float32

    if mixed_precision == "bf16":
        return device, True, torch.bfloat16
    if mixed_precision == "fp16":
        return device, True, torch.float16

    # auto: prefer bf16 on Ampere+ (RTX 3050, RTX A5000) for numerical stability
    if torch.cuda.is_bf16_supported():
        return device, True, torch.bfloat16
    return device, True, torch.float16


@torch.no_grad()
def evaluate_loader(
    model: BinaryFloorSegFormer,
    loader: DataLoader,
    criterion: SafetyFloorLoss,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    cfg: ProjectConfig,
) -> tuple[float, SegmentationSummary]:
    model.eval()
    acc = SafetyMetricsAccumulator(steering_cfg=cfg.steering)
    total_loss = 0.0
    total_items = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        targets = masks.float().cpu().numpy()

        bsz = images.shape[0]
        total_loss += float(loss.item()) * bsz
        total_items += bsz
        acc.update(probs, targets)

    avg_loss = total_loss / max(1, total_items)
    return avg_loss, acc.compute()


def build_optimizer_and_scheduler(
    model: BinaryFloorSegFormer,
    cfg: ProjectConfig,
    remaining_epochs: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.CosineAnnealingLR]:
    groups = model.parameter_groups(
        lr_encoder=cfg.training.lr_encoder,
        lr_head=cfg.training.lr_head,
        weight_decay=cfg.training.weight_decay,
    )
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, remaining_epochs), eta_min=1e-6
    )
    return optimizer, scheduler


def run_training(
    cfg: ProjectConfig,
    output_dir: Path,
    device_arg: str = "auto",
    offline_test_model: bool = False,
) -> Path:
    """Execute fine-tuning and return path to best.pt checkpoint."""
    seed_everything(cfg.seed)
    device, use_amp, amp_dtype = resolve_device_and_amp(device_arg, cfg.training.mixed_precision)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_split_csv(cfg.data.train_csv)
    val_records = load_split_csv(cfg.data.val_csv)

    train_ds = FloorSegDataset(
        train_records,
        width=cfg.model.input_width,
        height=cfg.model.input_height,
        augment=True,
    )
    val_ds = FloorSegDataset(
        val_records,
        width=cfg.model.input_width,
        height=cfg.model.input_height,
        augment=False,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=pin,
        drop_last=False,
    )

    if offline_test_model:
        model = BinaryFloorSegFormer.from_config_for_testing().to(device)
    else:
        model = BinaryFloorSegFormer.from_pretrained(
            pretrained_id=cfg.model.pretrained_id,
            floor_keywords=cfg.model.floor_label_keywords,
        ).to(device)

    criterion = SafetyFloorLoss(
        bce_weight=cfg.loss.bce_weight,
        dice_weight=cfg.loss.dice_weight,
        pos_weight=cfg.loss.pos_weight,
        bottom_roi_weight=cfg.loss.bottom_roi_weight,
        roi_top_ratio=cfg.steering.roi_top_ratio,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    warmup_epochs = max(0, min(cfg.training.warmup_freeze_epochs, cfg.training.epochs))
    encoder_frozen = warmup_epochs > 0
    model.set_encoder_frozen(encoder_frozen)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        cfg,
        remaining_epochs=warmup_epochs if encoder_frozen else cfg.training.epochs,
    )

    # Save config snapshot
    with (output_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "experiment_name": cfg.experiment_name,
                "seed": cfg.seed,
                "pretrained_id": cfg.model.pretrained_id,
                "floor_class_ids": model.floor_class_ids,
                "input_width": cfg.model.input_width,
                "input_height": cfg.model.input_height,
                "batch_size": cfg.training.batch_size,
                "epochs": cfg.training.epochs,
                "device": str(device),
                "amp": str(amp_dtype) if use_amp else "off",
            },
            fh,
            sort_keys=False,
        )

    history_path = output_dir / "history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_loss",
                "val_floor_iou",
                "val_dice_f1",
                "val_lower_roi_precision",
                "val_lower_roi_fsr",
                "val_decision_acc",
                "val_composite",
                "epoch_sec",
            ]
        )

    best_score = -1.0
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    epochs_without_improve = 0

    print(
        f"Training on {device} (AMP={amp_dtype if use_amp else 'off'}) | "
        f"train={len(train_ds)} val={len(val_ds)} | batch_size={cfg.training.batch_size} | "
        f"floor_ids={model.floor_class_ids}"
    )

    for epoch in range(1, cfg.training.epochs + 1):
        t0 = time.perf_counter()

        # Unfreeze encoder after warmup epochs
        if encoder_frozen and epoch == warmup_epochs + 1:
            encoder_frozen = False
            model.set_encoder_frozen(False)
            optimizer, scheduler = build_optimizer_and_scheduler(
                model, cfg, remaining_epochs=cfg.training.epochs - warmup_epochs
            )
            print(f"[Epoch {epoch}] Unfroze SegFormer encoder (lr_encoder={cfg.training.lr_encoder})")

        model.train()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{cfg.training.epochs:02d}", leave=False)
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                optimizer.step()

            bsz = images.shape[0]
            running_loss += float(loss.item()) * bsz
            seen += bsz
            pbar.set_postfix(loss=f"{running_loss / max(1, seen):.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics = evaluate_loader(
            model, val_loader, criterion, device, use_amp, amp_dtype, cfg
        )
        val_score = val_metrics.composite_score()
        elapsed = time.perf_counter() - t0

        with history_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.5f}",
                    f"{val_loss:.5f}",
                    f"{val_metrics.floor_iou:.5f}",
                    f"{val_metrics.dice_f1:.5f}",
                    f"{val_metrics.lower_roi_precision:.5f}",
                    f"{val_metrics.lower_roi_false_safe_rate:.5f}",
                    f"{val_metrics.decision_accuracy:.5f}",
                    f"{val_score:.5f}",
                    f"{elapsed:.2f}",
                ]
            )

        checkpoint = {
            "state_dict": model.state_dict(),
            "pretrained_id": cfg.model.pretrained_id,
            "floor_class_ids": model.floor_class_ids,
            "input_width": cfg.model.input_width,
            "input_height": cfg.model.input_height,
            "epoch": epoch,
            "val_composite_score": val_score,
            "offline_test_model": offline_test_model,
        }
        torch.save(checkpoint, last_path)

        improved = val_score > best_score
        if improved:
            best_score = val_score
            epochs_without_improve = 0
            torch.save(checkpoint, best_path)
            marker = " *BEST*"
        else:
            epochs_without_improve += 1
            marker = ""

        print(
            f"Epoch {epoch:02d}/{cfg.training.epochs:02d} ({elapsed:4.1f}s) | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"IoU={val_metrics.floor_iou*100:5.1f}% F1={val_metrics.dice_f1*100:5.1f}% "
            f"FSR={val_metrics.lower_roi_false_safe_rate*100:4.1f}% "
            f"SteerAcc={val_metrics.decision_accuracy*100:5.1f}%{marker}"
        )

        if (
            cfg.training.early_stopping_patience > 0
            and epochs_without_improve >= cfg.training.early_stopping_patience
        ):
            print(
                f"Early stopping triggered after {cfg.training.early_stopping_patience} epochs without improvement."
            )
            break

    print(f"Training complete! Best checkpoint saved to: {best_path}")
    return best_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune pre-trained SegFormer-B0 on indoor floor masks.")
    parser.add_argument("--config", default=Path("configs/finetune_pretrained.yaml"), type=Path)
    parser.add_argument("--output-dir", default=None, type=Path, help="Run output directory")
    parser.add_argument("--epochs", default=None, type=int, help="Override epochs")
    parser.add_argument("--batch-size", default=None, type=int, help="Override batch size (e.g. 8 on 3050, 32 on A5000)")
    parser.add_argument("--train-csv", default=None, type=str, help="Override train CSV path")
    parser.add_argument("--val-csv", default=None, type=str, help="Override val CSV path")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--offline-test-model", action="store_true", help="Use tiny random SegFormer for offline tests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.train_csv is not None:
        cfg.data.train_csv = args.train_csv
    if args.val_csv is not None:
        cfg.data.val_csv = args.val_csv

    out_dir = args.output_dir or (Path("runs") / cfg.experiment_name)
    run_training(
        cfg=cfg,
        output_dir=out_dir,
        device_arg=args.device,
        offline_test_model=args.offline_test_model,
    )


if __name__ == "__main__":
    main()
