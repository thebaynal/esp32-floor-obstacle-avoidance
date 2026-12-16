#!/usr/bin/env python3
"""Live RTX 3050 inference & continuous steering HUD (webcam, video, or ESP32-CAM MJPEG).

Examples:
    python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source webcam
    python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source data/raw_videos/test_unseen.mp4 --save-video demo_out.mp4
    python scripts/infer_live.py --model exports/floor_seg_b0.onnx --source http://192.168.1.50:81/stream
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

# OpenCV's bundled Qt5 on Linux only ships the 'xcb' plugin; force XWayland on Wayland/Hyprland.
if os.environ.get("QT_QPA_PLATFORM", "").lower().startswith("wayland") and os.environ.get("DISPLAY"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np

from floor_seg.config import load_config
from floor_seg.predictor import OnnxFloorPredictor, render_hud


class LatestFrameStream:
    """Background grabber for live HTTP/MJPEG/webcam streams that drops stale buffered frames."""

    def __init__(self, source: int | str) -> None:
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._latest = frame

    def read(self, timeout_s: float = 2.0) -> tuple[bool, np.ndarray | None]:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            with self._lock:
                if self._latest is not None:
                    frame = self._latest
                    self._latest = None
                    return True, frame
            time.sleep(0.002)
        return False, None

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live ONNX floor segmentation & steering HUD.")
    parser.add_argument("--model", required=True, type=Path, help="Path to exported .onnx model")
    parser.add_argument("--config", default=Path("configs/finetune_pretrained.yaml"), type=Path)
    parser.add_argument(
        "--source",
        default="webcam",
        help="'webcam', camera index (e.g. '0'), video path, or ESP32-CAM stream URL",
    )
    parser.add_argument("--save-video", default=None, type=Path, help="Optional output .mp4 path")
    parser.add_argument("--headless", action="store_true", help="Disable GUI window (benchmark/save only)")
    parser.add_argument("--max-frames", default=0, type=int, help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution instead of CUDA")
    parser.add_argument("--no-smooth", action="store_true", help="Disable temporal EMA smoothing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    predictor = OnnxFloorPredictor(
        onnx_path=args.model,
        steering_cfg=cfg.steering,
        prefer_cuda=not args.cpu,
    )
    print(
        f"Loaded {args.model} | Provider: {predictor.active_provider} | "
        f"Input: {predictor.input_width}x{predictor.input_height}"
    )

    is_live_stream = False
    if args.source.lower() == "webcam":
        source: int | str = 0
        is_live_stream = True
    elif args.source.isdigit():
        source = int(args.source)
        is_live_stream = True
    elif args.source.startswith(("http://", "https://", "rtsp://")):
        source = args.source
        is_live_stream = True
    else:
        source = args.source

    reader: LatestFrameStream | cv2.VideoCapture
    if is_live_stream:
        reader = LatestFrameStream(source)
    else:
        reader = cv2.VideoCapture(source)
        if not reader.isOpened():
            raise RuntimeError(f"Failed to open video file: {source}")

    writer: cv2.VideoWriter | None = None
    frame_count = 0
    total_infer_ms = 0.0
    t_start = time.perf_counter()
    fps_ema = 0.0
    last_t = time.perf_counter()

    try:
        while True:
            ok, frame = reader.read()
            if not ok or frame is None:
                break

            prob_map, decision, infer_ms = predictor.predict(frame, smooth=not args.no_smooth)
            frame_count += 1
            total_infer_ms += infer_ms

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            last_t = now
            fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)

            vis = render_hud(
                bgr_frame=frame,
                prob_map=prob_map,
                decision=decision,
                steering_cfg=cfg.steering,
                fps=fps_ema,
                infer_ms=infer_ms,
                provider_name=predictor.active_provider,
            )

            if args.save_video is not None:
                if writer is None:
                    args.save_video.parent.mkdir(parents=True, exist_ok=True)
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(args.save_video), fourcc, 20.0, (w, h))
                writer.write(vis)

            if not args.headless:
                cv2.imshow("Floor Segmentation Obstacle Avoidance (Press Q to quit)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    avg_infer = total_infer_ms / max(1, frame_count)
    print(
        f"Processed {frame_count} frames in {elapsed:.2f}s "
        f"(avg FPS={frame_count / elapsed:.1f}, avg model infer={avg_infer:.2f} ms)"
    )


if __name__ == "__main__":
    main()
