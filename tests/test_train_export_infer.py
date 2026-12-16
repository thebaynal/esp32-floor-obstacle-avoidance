"""End-to-end tests: session splits, safety loss, smoke training, evaluation, ONNX export & inference."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from export_onnx import export_model_to_onnx
from floor_seg.config import ProjectConfig
from floor_seg.losses import SafetyFloorLoss
from floor_seg.predictor import OnnxFloorPredictor, render_hud
from floor_seg.pretrained import BinaryFloorSegFormer
from prepare_splits import assign_sessions_to_splits, collect_session_pairs, write_split_csv
from train import run_training


def _create_synthetic_dataset(root: Path) -> tuple[Path, Path, Path]:
    """Create 3 separate sessions (train_room, val_room, test_unseen) with synthetic frames & masks."""
    frames_dir = root / "frames"
    masks_dir = root / "masks"
    splits_dir = root / "splits"

    rng = np.random.default_rng(7)
    for session, count in [("hallway_glare", 4), ("val_room", 2), ("test_unseen", 2)]:
        (frames_dir / session).mkdir(parents=True, exist_ok=True)
        (masks_dir / session).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
            mask = np.zeros((240, 320), dtype=np.uint8)
            # Lower half is floor, with alternating left/right obstacle block
            mask[120:, :] = 255
            if i % 2 == 0:
                mask[120:, :110] = 0
                img[120:, :110] = (20, 20, 180)
            else:
                mask[120:, 210:] = 0
                img[120:, 210:] = (180, 20, 20)

            cv2.imwrite(str(frames_dir / session / f"{session}_{i:04d}.jpg"), img)
            cv2.imwrite(str(masks_dir / session / f"{session}_{i:04d}.png"), mask)

    return frames_dir, masks_dir, splits_dir


def test_session_splits_prevent_room_leakage(tmp_path: Path) -> None:
    frames_dir, masks_dir, splits_dir = _create_synthetic_dataset(tmp_path)
    sessions = collect_session_pairs(frames_dir, masks_dir)
    split_map = assign_sessions_to_splits(list(sessions.keys()))

    assert split_map["train"] == ["hallway_glare"]
    assert split_map["val"] == ["val_room"]
    assert split_map["test"] == ["test_unseen"]

    assert set(split_map["train"]).isdisjoint(split_map["val"])
    assert set(split_map["train"]).isdisjoint(split_map["test"])
    assert set(split_map["val"]).isdisjoint(split_map["test"])

    with pytest.raises(ValueError):
        assign_sessions_to_splits(
            list(sessions.keys()), val_sessions=["val_room"], test_sessions=["val_room"]
        )


def test_safety_floor_loss_penalizes_lower_roi_false_safe_harder() -> None:
    loss_fn = SafetyFloorLoss(
        bce_weight=1.0, dice_weight=0.0, pos_weight=0.75, bottom_roi_weight=2.0, roi_top_ratio=0.5
    )
    target_all_obstacle = torch.zeros(1, 1, 32, 32)
    target_all_floor = torch.ones(1, 1, 32, 32)

    # Dangerous False-Safe in bottom half vs harmless False-Obstacle in bottom half
    logits_false_safe = torch.full((1, 1, 32, 32), -4.0)
    logits_false_safe[:, :, 16:, :] = +4.0  # obstacle predicted as floor in bottom half!

    logits_false_obs = torch.full((1, 1, 32, 32), +4.0)
    logits_false_obs[:, :, 16:, :] = -4.0  # floor predicted as obstacle in bottom half

    loss_fs = loss_fn(logits_false_safe, target_all_obstacle)
    loss_fo = loss_fn(logits_false_obs, target_all_floor)
    assert float(loss_fs) > float(loss_fo)

    # Bottom-half error penalized harder than top-half error
    logits_top_err = torch.full((1, 1, 32, 32), -4.0)
    logits_top_err[:, :, :16, :] = +4.0
    loss_top = loss_fn(logits_top_err, target_all_obstacle)
    assert float(loss_fs) > float(loss_top)


def test_end_to_end_smoke_train_eval_export_and_onnx_infer(tmp_path: Path) -> None:
    frames_dir, masks_dir, splits_dir = _create_synthetic_dataset(tmp_path)
    sessions = collect_session_pairs(frames_dir, masks_dir)
    split_map = assign_sessions_to_splits(list(sessions.keys()))
    for split_name, names in split_map.items():
        write_split_csv(splits_dir / f"{split_name}.csv", sessions, names)

    cfg = ProjectConfig()
    cfg.model.input_width = 128
    cfg.model.input_height = 96
    cfg.data.train_csv = str(splits_dir / "train.csv")
    cfg.data.val_csv = str(splits_dir / "val.csv")
    cfg.data.test_csv = str(splits_dir / "test.csv")
    cfg.data.num_workers = 0
    cfg.training.epochs = 2
    cfg.training.warmup_freeze_epochs = 1
    cfg.training.batch_size = 2

    run_dir = tmp_path / "run_smoke"
    best_ckpt = run_training(
        cfg=cfg,
        output_dir=run_dir,
        device_arg="cpu",
        offline_test_model=True,
    )
    assert best_ckpt.exists()
    assert (run_dir / "history.csv").exists()

    # Load trained checkpoint & export to ONNX with parity verification
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model = BinaryFloorSegFormer.from_config_for_testing(
        floor_class_ids=ckpt["floor_class_ids"]
    )
    model.load_state_dict(ckpt["state_dict"])

    onnx_path = tmp_path / "floor_seg_smoke.onnx"
    max_diff = export_model_to_onnx(
        model=model,
        output_path=onnx_path,
        input_width=128,
        input_height=96,
        verify_atol=1e-4,
    )
    assert onnx_path.exists()
    assert max_diff < 1e-4

    # Run ONNX predictor + HUD rendering on a test image
    predictor = OnnxFloorPredictor(onnx_path, steering_cfg=cfg.steering, prefer_cuda=False)
    sample_bgr = cv2.imread(str(frames_dir / "test_unseen" / "test_unseen_0000.jpg"))
    assert sample_bgr is not None
    prob, decision, infer_ms = predictor.predict(sample_bgr)
    assert prob.shape == (96, 128)
    assert 0.0 <= float(prob.min()) <= float(prob.max()) <= 1.0
    assert decision.action_4class in {"FORWARD", "VEER_LEFT", "VEER_RIGHT", "STOP"}
    assert infer_ms >= 0.0

    hud = render_hud(sample_bgr, prob, decision, cfg.steering, fps=60.0, infer_ms=infer_ms, provider_name="CPU")
    assert hud.shape == sample_bgr.shape

    # Run evaluate.py CLI on the smoke checkpoint and confirm outputs are created
    eval_dir = tmp_path / "eval_out"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--checkpoint",
            str(best_ckpt),
            "--test-csv",
            str(splits_dir / "test.csv"),
            "--output-dir",
            str(eval_dir),
            "--device",
            "cpu",
            "--no-compare-zero-shot",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "EVALUATION REPORT" in res.stdout
    assert (eval_dir / "metrics.json").exists()
    assert (eval_dir / "steering_confusion_matrix.png").exists()
    assert (eval_dir / "worst_errors_grid.png").exists()
    metrics_data = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_data["finetuned"]["num_samples"] == 2
