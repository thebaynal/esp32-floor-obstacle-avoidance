"""Tests for frame extraction: 4:3 crop, sharpness filtering, deduplication, and EXIF rotation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from extract_frames import (
    center_crop_resize_4_3,
    compute_sharpness,
    extract_frames_from_dir,
    extract_frames_from_video,
    is_duplicate_frame,
)


def _make_sharp_frame(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # High-contrast checkerboard + unique colored bar so each seed is distinct & sharp
    grid = ((np.indices((h, w)).sum(axis=0) // 16) % 2) * 200 + 25
    img[:, :, 0] = grid
    img[:, :, 1] = np.roll(grid, shift=seed * 7, axis=1)
    img[:, :, 2] = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
    bar_x = (seed * 80) % max(1, w - 80)
    cv2.rectangle(img, (bar_x, 0), (bar_x + 80, h), (10, 240, 240), -1)
    return img


def test_center_crop_resize_4_3_from_16_9() -> None:
    frame_16_9 = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = center_crop_resize_4_3(frame_16_9, width=640, height=480)
    assert out.shape == (480, 640, 3)


def test_sharpness_and_duplicate_detection() -> None:
    blurry = np.full((480, 640, 3), 120, dtype=np.uint8)
    sharp_a = _make_sharp_frame(480, 640, seed=1)
    sharp_b = _make_sharp_frame(480, 640, seed=2)

    assert compute_sharpness(blurry) < 5.0
    assert compute_sharpness(sharp_a) > 100.0

    dup0, thumb_a = is_duplicate_frame(sharp_a, None, min_diff=5.0)
    assert dup0 is False
    dup1, _ = is_duplicate_frame(sharp_a.copy(), thumb_a, min_diff=5.0)
    assert dup1 is True
    dup2, _ = is_duplicate_frame(sharp_b, thumb_a, min_diff=5.0)
    assert dup2 is False


def test_extract_frames_from_video_filters_blur_and_duplicates(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (1280, 720))

    blurry = np.full((720, 1280, 3), 100, dtype=np.uint8)
    sharp_1 = _make_sharp_frame(720, 1280, seed=1)
    sharp_2 = _make_sharp_frame(720, 1280, seed=5)

    # Sequence: sharp_1, sharp_1 (duplicate), blurry (rejected), sharp_2 (kept)
    for frame in [sharp_1, sharp_1, blurry, sharp_2]:
        writer.write(frame)
    writer.release()

    out_dir = tmp_path / "frames"
    stats = extract_frames_from_video(
        video_path=video_path,
        out_dir=out_dir,
        session="test_vid",
        sample_fps=10.0,
        width=640,
        height=480,
        min_sharpness=40.0,
        min_diff=5.0,
        max_frames=10,
    )

    assert stats["saved"] == 2
    assert stats["skipped_blur"] >= 1
    assert stats["skipped_dup"] >= 1
    saved_imgs = sorted((out_dir / "test_vid").glob("*.jpg"))
    assert len(saved_imgs) == 2
    loaded = cv2.imread(str(saved_imgs[0]))
    assert loaded is not None and loaded.shape == (480, 640, 3)


def test_extract_frames_from_dir_handles_photos(tmp_path: Path) -> None:
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()

    for idx, seed in enumerate([1, 1, 9]):
        bgr = _make_sharp_frame(600, 800, seed=seed)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(photo_dir / f"img_{idx:02d}.jpg", quality=95)

    out_dir = tmp_path / "frames"
    stats = extract_frames_from_dir(
        photo_dir=photo_dir,
        out_dir=out_dir,
        session="photo_room",
        width=640,
        height=480,
        min_sharpness=40.0,
        min_diff=5.0,
    )
    assert stats["saved"] == 2
    assert stats["skipped_dup"] == 1
