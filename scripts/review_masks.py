#!/usr/bin/env python3
"""Lightweight OpenCV brush reviewer to quickly fix auto-generated floor masks.

Controls:
    Left-click drag   : Paint SAFE FLOOR (green / 255)
    Right-click drag  : Paint OBSTACLE   (red   / 0)
    [ / ]             : Decrease / increase brush radius
    U                 : Undo last brush stroke
    O                 : Cycle overlay opacity (0% / 35% / 65%)
    Space / Enter / N : Save & next image
    P / B             : Save & previous image
    D                 : Discard bad image + mask (moves to data/discarded/)
    Q / Esc           : Save & quit

Example:
    python scripts/review_masks.py --session chairs_tables
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# OpenCV's bundled Qt5 on Linux only ships the 'xcb' plugin; force XWayland on Wayland/Hyprland.
if os.environ.get("QT_QPA_PLATFORM", "").lower().startswith("wayland") and os.environ.get("DISPLAY"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive brush tool to touch up binary floor masks.")
    parser.add_argument("--frames-dir", default=Path("data/frames"), type=Path)
    parser.add_argument("--masks-dir", default=Path("data/masks"), type=Path)
    parser.add_argument("--discard-dir", default=Path("data/discarded"), type=Path)
    parser.add_argument("--session", default="", help="Only review a single session folder")
    parser.add_argument("--start-index", default=0, type=int, help="0-based index to resume from")
    parser.add_argument("--brush-radius", default=18, type=int, help="Initial brush radius in pixels")
    return parser.parse_args()


class MaskEditor:
    def __init__(self, frames_dir: Path, masks_dir: Path, discard_dir: Path, brush_radius: int) -> None:
        self.frames_dir = frames_dir
        self.masks_dir = masks_dir
        self.discard_dir = discard_dir
        self.brush_radius = max(2, brush_radius)
        self.opacity_levels = [0.38, 0.65, 0.0]
        self.opacity_idx = 0

        self.mask: np.ndarray = np.zeros((480, 640), dtype=np.uint8)
        self.undo_stack: list[np.ndarray] = []
        self.drawing_val: int | None = None
        self.last_pt: tuple[int, int] | None = None
        self.cursor_pt: tuple[int, int] = (-100, -100)
        self.dirty = False

    def load_pair(self, img_path: Path) -> tuple[np.ndarray, Path]:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read {img_path}")
        rel = img_path.relative_to(self.frames_dir)
        mask_path = (self.masks_dir / rel).with_suffix(".png")
        if mask_path.exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is None:
                m = np.zeros(bgr.shape[:2], dtype=np.uint8)
            elif m.shape[:2] != bgr.shape[:2]:
                m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.mask = ((m >= 128).astype(np.uint8)) * 255
        else:
            self.mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
        self.undo_stack.clear()
        self.dirty = False
        return bgr, mask_path

    def save_mask(self, mask_path: Path) -> None:
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(mask_path), self.mask)
        self.dirty = False

    def _push_undo(self) -> None:
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)

    def undo(self) -> None:
        if self.undo_stack:
            self.mask = self.undo_stack.pop()
            self.dirty = True

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        self.cursor_pt = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._push_undo()
            self.drawing_val = 255
            self.last_pt = (x, y)
            cv2.circle(self.mask, (x, y), self.brush_radius, 255, -1)
            self.dirty = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._push_undo()
            self.drawing_val = 0
            self.last_pt = (x, y)
            cv2.circle(self.mask, (x, y), self.brush_radius, 0, -1)
            self.dirty = True
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing_val is not None:
            if self.last_pt is not None:
                cv2.line(
                    self.mask, self.last_pt, (x, y), self.drawing_val, self.brush_radius * 2
                )
            cv2.circle(self.mask, (x, y), self.brush_radius, self.drawing_val, -1)
            self.last_pt = (x, y)
            self.dirty = True
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drawing_val = None
            self.last_pt = None

    def render(self, bgr: np.ndarray, idx: int, total: int, label: str) -> np.ndarray:
        alpha = self.opacity_levels[self.opacity_idx]
        if alpha > 0.0:
            overlay = np.zeros_like(bgr)
            overlay[self.mask >= 128] = (40, 210, 40)
            overlay[self.mask < 128] = (30, 30, 210)
            vis = cv2.addWeighted(bgr, 1.0 - alpha, overlay, alpha, 0.0)
        else:
            vis = bgr.copy()

        # Draw brush cursor outline
        cv2.circle(vis, self.cursor_pt, self.brush_radius, (255, 255, 255), 1)

        # Header HUD bar
        bar = np.full((56, vis.shape[1], 3), 24, dtype=np.uint8)
        status = "*" if self.dirty else ""
        cv2.putText(
            bar,
            f"[{idx + 1}/{total}] {label}{status}  |  Brush:{self.brush_radius}px  Opacity:{int(alpha*100)}%",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            "L-Drag:Floor(Green)  R-Drag:Obstacle(Red)  [/]:Size  U:Undo  O:Opacity  Space:Next  P:Prev  D:Discard  Q:Quit",
            (10, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([bar, vis])


def main() -> None:
    args = parse_args()
    search_root = args.frames_dir / args.session if args.session else args.frames_dir
    if not search_root.exists():
        raise FileNotFoundError(f"Frames directory not found: {search_root}")

    images = sorted(
        p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images found under {search_root}")

    editor = MaskEditor(args.frames_dir, args.masks_dir, args.discard_dir, args.brush_radius)
    win = "Floor Mask Reviewer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # Adjust y-coordinate by header bar height (56px)
    def mouse_cb(event: int, x: int, y: int, flags: int, param: object) -> None:
        editor.on_mouse(event, x, max(0, y - 56), flags, param)

    cv2.setMouseCallback(win, mouse_cb)

    idx = max(0, min(args.start_index, len(images) - 1))
    bgr, mask_path = editor.load_pair(images[idx])

    while True:
        rel_str = str(images[idx].relative_to(args.frames_dir))
        canvas = editor.render(bgr, idx, len(images), rel_str)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(15) & 0xFF

        if key in (ord("q"), 27):  # Q or Esc
            editor.save_mask(mask_path)
            print(f"Saved progress. Resume later with --start-index {idx}")
            break
        elif key in (ord(" "), 13, ord("n")):  # Space / Enter / N
            editor.save_mask(mask_path)
            if idx + 1 < len(images):
                idx += 1
                bgr, mask_path = editor.load_pair(images[idx])
            else:
                print("Reached the end of the session! All masks saved.")
                break
        elif key in (ord("p"), ord("b")):
            editor.save_mask(mask_path)
            if idx > 0:
                idx -= 1
                bgr, mask_path = editor.load_pair(images[idx])
        elif key == ord("["):
            editor.brush_radius = max(2, editor.brush_radius - 4)
        elif key == ord("]"):
            editor.brush_radius = min(80, editor.brush_radius + 4)
        elif key == ord("u"):
            editor.undo()
        elif key == ord("o"):
            editor.opacity_idx = (editor.opacity_idx + 1) % len(editor.opacity_levels)
        elif key == ord("d"):
            # Reversible discard
            rel = images[idx].relative_to(args.frames_dir)
            dst_img = args.discard_dir / "frames" / rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(images[idx]), str(dst_img))
            if mask_path.exists():
                dst_mask = (args.discard_dir / "masks" / rel).with_suffix(".png")
                dst_mask.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(mask_path), str(dst_mask))
            print(f"Discarded {rel} -> {dst_img}")
            images.pop(idx)
            if not images:
                print("No images remaining.")
                break
            idx = min(idx, len(images) - 1)
            bgr, mask_path = editor.load_pair(images[idx])

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
