#!/usr/bin/env python3
"""Extract crisp, deduplicated 640x480 (4:3) frames from phone videos or photo folders.

Examples:
    python scripts/extract_frames.py --input data/raw_videos/hallway_glare.mp4 --session hallway_glare
    python scripts/extract_frames.py --input data/raw_photos/room1/ --session room1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def center_crop_resize_4_3(bgr: np.ndarray, width: int = 640, height: int = 480) -> np.ndarray:
    """Center-crop to target aspect ratio (default 4:3) and resize without distortion."""
    src_h, src_w = bgr.shape[:2]
    target_aspect = width / float(height)
    src_aspect = src_w / float(src_h)

    if abs(src_aspect - target_aspect) > 1e-3:
        if src_aspect > target_aspect:
            new_w = max(1, int(round(src_h * target_aspect)))
            x0 = (src_w - new_w) // 2
            bgr = bgr[:, x0 : x0 + new_w]
        else:
            new_h = max(1, int(round(src_w / target_aspect)))
            y0 = (src_h - new_h) // 2
            bgr = bgr[y0 : y0 + new_h, :]

    interp = cv2.INTER_AREA if (bgr.shape[1] >= width and bgr.shape[0] >= height) else cv2.INTER_LINEAR
    return cv2.resize(bgr, (width, height), interpolation=interp)


def compute_sharpness(bgr: np.ndarray) -> float:
    """Estimate sharpness via Laplacian variance (higher = sharper)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _thumbnail_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def is_duplicate_frame(
    bgr: np.ndarray,
    prev_thumb: np.ndarray | None,
    min_diff: float = 5.0,
) -> tuple[bool, np.ndarray]:
    """Return (is_duplicate, current_thumb) using mean absolute difference on 64x48 gray thumbnail."""
    thumb = _thumbnail_gray(bgr)
    if prev_thumb is None:
        return False, thumb
    diff = float(np.mean(np.abs(thumb - prev_thumb)))
    return diff < min_diff, thumb


def read_image_with_exif(path: Path) -> np.ndarray:
    """Load an image file honoring phone EXIF orientation, returning BGR uint8."""
    with Image.open(path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def extract_frames_from_video(
    video_path: Path,
    out_dir: Path,
    session: str,
    sample_fps: float = 2.0,
    width: int = 640,
    height: int = 480,
    min_sharpness: float = 40.0,
    min_diff: float = 5.0,
    max_frames: int = 60,
    jpeg_quality: int = 92,
) -> dict[str, int]:
    """Extract sharp, deduplicated 4:3 frames from a video into out_dir/session."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or np.isnan(src_fps):
        src_fps = 30.0
    step = max(1, int(round(src_fps / max(sample_fps, 0.1))))

    # For long videos (e.g. 1-2+ min), pace sampling across the entire duration
    # instead of filling max_frames from just the first 20 seconds.
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames > 0 and total_frames > 0:
        paced_step = int(total_frames / (max_frames * 1.35))
        step = max(step, paced_step)

    session_dir = out_dir / session
    session_dir.mkdir(parents=True, exist_ok=True)

    stats = {"read": 0, "saved": 0, "skipped_blur": 0, "skipped_dup": 0}
    prev_thumb: np.ndarray | None = None
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1
            stats["read"] += 1

            resized = center_crop_resize_4_3(frame, width=width, height=height)
            sharp = compute_sharpness(resized)
            if sharp < min_sharpness:
                stats["skipped_blur"] += 1
                continue

            dup, thumb = is_duplicate_frame(resized, prev_thumb, min_diff=min_diff)
            if dup:
                stats["skipped_dup"] += 1
                continue

            prev_thumb = thumb
            stats["saved"] += 1
            out_path = session_dir / f"{session}_{stats['saved']:04d}.jpg"
            cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

            if max_frames > 0 and stats["saved"] >= max_frames:
                break
    finally:
        cap.release()

    return stats


def extract_frames_from_dir(
    photo_dir: Path,
    out_dir: Path,
    session: str,
    width: int = 640,
    height: int = 480,
    min_sharpness: float = 40.0,
    min_diff: float = 5.0,
    max_frames: int = 0,
    jpeg_quality: int = 92,
) -> dict[str, int]:
    """Process a folder of phone photos with EXIF auto-rotation, blur filtering, and dedup."""
    files = sorted(
        p for p in photo_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported images found in {photo_dir}")

    session_dir = out_dir / session
    session_dir.mkdir(parents=True, exist_ok=True)

    stats = {"read": 0, "saved": 0, "skipped_blur": 0, "skipped_dup": 0}
    prev_thumb: np.ndarray | None = None

    for img_path in files:
        stats["read"] += 1
        bgr = read_image_with_exif(img_path)
        resized = center_crop_resize_4_3(bgr, width=width, height=height)
        if compute_sharpness(resized) < min_sharpness:
            stats["skipped_blur"] += 1
            continue

        dup, thumb = is_duplicate_frame(resized, prev_thumb, min_diff=min_diff)
        if dup:
            stats["skipped_dup"] += 1
            continue

        prev_thumb = thumb
        stats["saved"] += 1
        out_path = session_dir / f"{session}_{stats['saved']:04d}.jpg"
        cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

        if max_frames > 0 and stats["saved"] >= max_frames:
            break

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract clean, deduplicated 640x480 frames from phone videos or photo folders."
    )
    parser.add_argument("--input", required=True, type=Path, help="Video file or folder of photos/videos")
    parser.add_argument("--session", default="", help="Session folder name (defaults to input stem)")
    parser.add_argument("--output-dir", default=Path("data/frames"), type=Path, help="Output frames root")
    parser.add_argument("--sample-fps", default=2.0, type=float, help="Target sampling rate for videos")
    parser.add_argument("--width", default=640, type=int, help="Output width (default: 640)")
    parser.add_argument("--height", default=480, type=int, help="Output height (default: 480)")
    parser.add_argument(
        "--min-sharpness",
        default=40.0,
        type=float,
        help="Minimum Laplacian variance to keep frame (lower keeps softer frames)",
    )
    parser.add_argument(
        "--min-diff",
        default=5.0,
        type=float,
        help="Minimum mean pixel diff vs previous saved frame to avoid duplicates",
    )
    parser.add_argument(
        "--max-frames",
        default=60,
        type=int,
        help="Max frames per video/session (0 = unlimited)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inp: Path = args.input
    if not inp.exists():
        raise FileNotFoundError(f"Input path does not exist: {inp}")

    if inp.is_file():
        session = args.session or inp.stem
        stats = extract_frames_from_video(
            video_path=inp,
            out_dir=args.output_dir,
            session=session,
            sample_fps=args.sample_fps,
            width=args.width,
            height=args.height,
            min_sharpness=args.min_sharpness,
            min_diff=args.min_diff,
            max_frames=args.max_frames,
        )
        print(f"[{session}] {stats} -> {args.output_dir / session}")
    else:
        # Directory: recursively discover videos (supporting nested folders like Me/, Renzzo/, Sean/)
        videos = sorted(
            p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if videos:
            for vid in videos:
                rel_parent = vid.parent.relative_to(inp)
                if str(rel_parent) != ".":
                    prefix = "_".join(rel_parent.parts).lower().replace(" ", "_")
                    session = f"{prefix}_{vid.stem}"
                else:
                    session = vid.stem
                stats = extract_frames_from_video(
                    video_path=vid,
                    out_dir=args.output_dir,
                    session=session,
                    sample_fps=args.sample_fps,
                    width=args.width,
                    height=args.height,
                    min_sharpness=args.min_sharpness,
                    min_diff=args.min_diff,
                    max_frames=args.max_frames,
                )
                print(f"[{session}] {stats} -> {args.output_dir / session}")
        else:
            session = args.session or inp.name
            stats = extract_frames_from_dir(
                photo_dir=inp,
                out_dir=args.output_dir,
                session=session,
                width=args.width,
                height=args.height,
                min_sharpness=args.min_sharpness,
                min_diff=args.min_diff,
                max_frames=args.max_frames,
            )
            print(f"[{session}] {stats} -> {args.output_dir / session}")


if __name__ == "__main__":
    main()
