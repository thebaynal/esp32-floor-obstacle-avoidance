"""ONNX Runtime inference wrapper (CUDA/CPU), temporal smoothing, and live HUD renderer."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from floor_seg.config import SteeringConfig
from floor_seg.dataset import preprocess_bgr_to_tensor
from floor_seg.steering import SteeringDecision, compute_steering_from_mask


class OnnxFloorPredictor:
    """Runs exported floor_seg ONNX model on CUDA (RTX 3050) or CPU with EMA smoothing."""

    def __init__(
        self,
        onnx_path: str | Path,
        steering_cfg: SteeringConfig | None = None,
        prefer_cuda: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        self.steering_cfg = steering_cfg or SteeringConfig()
        if prefer_cuda and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        available = ort.get_available_providers()
        providers: list[str] = []
        if prefer_cuda and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=providers
        )
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        # Shape expected: [1, 3, H, W]
        self.input_height = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 288
        self.input_width = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 384

        self._ema_prob: np.ndarray | None = None

    def reset_smoothing(self) -> None:
        self._ema_prob = None

    def predict(
        self, bgr_frame: np.ndarray, smooth: bool = True
    ) -> tuple[np.ndarray, SteeringDecision, float]:
        """Run inference on a single BGR frame.

        Returns:
            prob_map: [H_in, W_in] float32 probabilities in [0, 1]
            decision: SteeringDecision computed from prob_map
            infer_ms: forward pass latency in milliseconds
        """
        chw = preprocess_bgr_to_tensor(bgr_frame, self.input_width, self.input_height)
        batch = chw[None, ...]

        t0 = time.perf_counter()
        out = self.session.run([self.output_name], {self.input_name: batch})[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        prob = np.asarray(out[0, 0], dtype=np.float32)
        if smooth and 0.0 < self.steering_cfg.ema_alpha < 1.0:
            if self._ema_prob is None or self._ema_prob.shape != prob.shape:
                self._ema_prob = prob.copy()
            else:
                alpha = self.steering_cfg.ema_alpha
                self._ema_prob = alpha * prob + (1.0 - alpha) * self._ema_prob
            prob_out = self._ema_prob
        else:
            prob_out = prob

        decision = compute_steering_from_mask(prob_out, self.steering_cfg)
        return prob_out, decision, infer_ms


def render_hud(
    bgr_frame: np.ndarray,
    prob_map: np.ndarray,
    decision: SteeringDecision,
    steering_cfg: SteeringConfig,
    fps: float,
    infer_ms: float,
    provider_name: str = "",
) -> np.ndarray:
    """Render translucent green floor / red obstacle mask, ROI zones, and steering HUD."""
    vis = bgr_frame.copy()
    h, w = vis.shape[:2]

    prob_resized = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
    floor_bin = prob_resized >= steering_cfg.floor_prob_threshold

    overlay = np.zeros_like(vis)
    overlay[floor_bin] = (40, 200, 40)      # Green = safe floor
    overlay[~floor_bin] = (30, 30, 210)     # Red = obstacle
    vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0.0)

    # Draw ROI and Danger Strip boundaries
    roi_y = int(round(h * steering_cfg.roi_top_ratio))
    danger_y = int(round(h * steering_cfg.danger_top_ratio))
    c1, c2 = w // 3, (2 * w) // 3
    dx0, dx1 = w // 4, (3 * w) // 4

    cv2.line(vis, (0, roi_y), (w, roi_y), (255, 255, 0), 2)
    cv2.line(vis, (c1, roi_y), (c1, h), (255, 255, 0), 1)
    cv2.line(vis, (c2, roi_y), (c2, h), (255, 255, 0), 1)
    cv2.rectangle(vis, (dx0, danger_y), (dx1, h - 1), (0, 165, 255), 2)

    # Draw steering arrow from bottom center
    origin = (w // 2, h - 20)
    if decision.action_4class == "STOP":
        tip_x = origin[0] + int(decision.steer * 70)
        tip_y = origin[1]
        arrow_color = (0, 0, 255)
    else:
        tip_x = origin[0] + int(decision.steer * 110)
        tip_y = origin[1] - int(max(0.25, decision.throttle) * 110)
        arrow_color = (0, 255, 255)
    cv2.arrowedLine(vis, origin, (tip_x, tip_y), arrow_color, 4, tipLength=0.3)

    # Top status banner
    banner_h = 88
    cv2.rectangle(vis, (0, 0), (w, banner_h), (20, 20, 20), -1)
    action_color = (0, 0, 255) if decision.action_4class == "STOP" else (0, 255, 120)
    cv2.putText(
        vis,
        f"ACTION: {decision.action}  |  Thr: {decision.throttle:.2f}  Steer: {decision.steer:+.2f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        action_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Clearance  L:{decision.free_left*100:4.0f}%  C:{decision.free_center*100:4.0f}%  "
        f"R:{decision.free_right*100:4.0f}%  Danger:{decision.free_danger*100:4.0f}%",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"FPS: {fps:5.1f}  Infer: {infer_ms:4.1f}ms  [{provider_name}]  L/R Wheels: "
        f"{decision.left_wheel:+.2f}/{decision.right_wheel:+.2f}",
        (12, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return vis
