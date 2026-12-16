#!/usr/bin/env python3
"""Auto-generate draft binary floor masks using pre-trained ADE20K SegFormer-B0.

Existing masks are preserved by default so hand-reviewed masks are never overwritten
unless --overwrite is explicitly passed.

Example:
    python scripts/auto_label.py --frames-dir data/frames --masks-dir data/masks
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from floor_seg.config import load_config
from floor_seg.dataset import preprocess_bgr_to_tensor
from floor_seg.pretrained import BinaryFloorSegFormer

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-label extracted frames with draft floor masks using pre-trained SegFormer."
    )
    parser.add_argument(
        "--config", default=Path("configs/finetune_pretrained.yaml"), type=Path
    )
    parser.add_argument("--frames-dir", default=Path("data/frames"), type=Path)
    parser.add_argument("--masks-dir", default=Path("data/masks"), type=Path)
    parser.add_argument(
        "--previews-dir",
        default=Path("data/previews"),
        type=Path,
        help="Optional directory to save side-by-side preview overlays (empty string disables)",
    )
    parser.add_argument("--session", default="", help="Only label a single session subfolder")
    parser.add_argument("--threshold", default=0.50, type=float, help="Floor probability threshold")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing masks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    search_root = args.frames_dir / args.session if args.session else args.frames_dir
    if not search_root.exists():
        raise FileNotFoundError(f"Frames directory not found: {search_root}")

    images = sorted(
        p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images found under {search_root}")

    print(f"Loading pre-trained model: {cfg.model.pretrained_id} on {device}...")
    model = BinaryFloorSegFormer.from_pretrained(
        pretrained_id=cfg.model.pretrained_id,
        floor_keywords=cfg.model.floor_label_keywords,
    ).to(device)
    model.eval()
    print(f"Matched drivable floor class IDs: {model.floor_class_ids}")

    labeled = 0
    skipped = 0

    with torch.no_grad():
        for img_path in tqdm(images, desc="Auto-labeling"):
            rel = img_path.relative_to(args.frames_dir)
            mask_path = (args.masks_dir / rel).with_suffix(".png")
            if mask_path.exists() and not args.overwrite:
                skipped += 1
                continue

            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]

            chw = preprocess_bgr_to_tensor(bgr, cfg.model.input_width, cfg.model.input_height)
            inp = torch.from_numpy(chw[None, ...]).to(device)
            prob = torch.sigmoid(model(inp))[0, 0].cpu().numpy()

            prob_full = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_uint8 = ((prob_full >= args.threshold).astype(np.uint8)) * 255

            mask_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mask_path), mask_uint8)
            labeled += 1

            if str(args.previews_dir):
                preview_path = (args.previews_dir / rel).with_suffix(".jpg")
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                overlay = np.zeros_like(bgr)
                overlay[mask_uint8 >= 128] = (40, 200, 40)
                overlay[mask_uint8 < 128] = (30, 30, 210)
                blended = cv2.addWeighted(bgr, 0.65, overlay, 0.35, 0.0)
                cv2.imwrite(str(preview_path), blended, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    print(f"Done! Created {labeled} draft masks, skipped {skipped} existing masks.")
    print("Next step: python scripts/review_masks.py --session <session_name>")


if __name__ == "__main__":
    main()
