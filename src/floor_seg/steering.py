"""Continuous obstacle-avoidance steering policy derived from a binary floor mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from floor_seg.config import SteeringConfig

ACTION_4CLASSES: tuple[str, ...] = ("FORWARD", "VEER_LEFT", "VEER_RIGHT", "STOP")


@dataclass(frozen=True)
class SteeringDecision:
    action: str          # FORWARD, VEER_LEFT, VEER_RIGHT, STOP_TURN_LEFT, STOP_TURN_RIGHT
    action_4class: str   # FORWARD, VEER_LEFT, VEER_RIGHT, STOP
    throttle: float      # Forward speed in [0.0, 1.0]
    steer: float         # Steering in [-1.0, +1.0] (- = left, + = right)
    left_wheel: float    # Differential drive left motor in [-1.0, 1.0]
    right_wheel: float   # Differential drive right motor in [-1.0, 1.0]
    free_left: float     # Fraction of open floor in lower-left zone
    free_center: float   # Fraction of open floor in lower-center zone
    free_right: float    # Fraction of open floor in lower-right zone
    free_danger: float   # Fraction of open floor directly in front bumper strip


def compute_steering_from_mask(
    floor_prob_or_mask: np.ndarray,
    cfg: SteeringConfig | None = None,
) -> SteeringDecision:
    """Compute continuous forward throttle & steering from a 2D floor probability/binary map.

    Args:
        floor_prob_or_mask: 2D array [H, W] with values in [0, 1] (or boolean / 0..255).
        cfg: Steering hyperparameters.
    """
    cfg = cfg or SteeringConfig()
    arr = np.asarray(floor_prob_or_mask, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D floor map [H, W], got shape {arr.shape}")
    if arr.max() > 1.0:
        arr = arr / 255.0

    h, w = arr.shape
    floor_bin = arr >= cfg.floor_prob_threshold

    roi_y0 = max(0, min(h - 1, int(round(h * cfg.roi_top_ratio))))
    danger_y0 = max(roi_y0, min(h - 1, int(round(h * cfg.danger_top_ratio))))

    c1 = w // 3
    c2 = (2 * w) // 3
    roi = floor_bin[roi_y0:h, :]
    free_left = float(roi[:, :c1].mean()) if c1 > 0 else 0.0
    free_center = float(roi[:, c1:c2].mean()) if c2 > c1 else 0.0
    free_right = float(roi[:, c2:].mean()) if w > c2 else 0.0

    # Front bumper strip: bottom danger_top_ratio..1.0 across center 50% width
    dx0 = w // 4
    dx1 = max(dx0 + 1, (3 * w) // 4)
    danger_strip = floor_bin[danger_y0:h, dx0:dx1]
    free_danger = float(danger_strip.mean())

    # 1. Imminent collision guard: stop forward motion and pivot toward clearer side
    if free_danger < cfg.danger_stop_threshold or (
        free_center < cfg.danger_stop_threshold
        and max(free_left, free_right) < cfg.danger_stop_threshold
    ):
        turn_right = free_right >= free_left
        steer = 0.8 if turn_right else -0.8
        throttle = 0.0
        action = "STOP_TURN_RIGHT" if turn_right else "STOP_TURN_LEFT"
        action_4class = "STOP"
    else:
        # 2. Continuous avoidance while still moving forward
        # Positive steer = turn right (when right side has more open floor than left)
        steer = cfg.kp_steer * (free_right - free_left)

        # If an obstacle sits dead-center at medium range, add a decisive avoidance push
        # toward whichever side has more open floor so the robot steers smoothly around it.
        if free_center < cfg.center_caution_threshold:
            caution_urgency = (cfg.center_caution_threshold - free_center) / max(
                cfg.center_caution_threshold, 1e-6
            )
            direction = 1.0 if free_right >= free_left else -1.0
            steer += direction * 0.55 * caution_urgency

        steer = float(np.clip(steer, -1.0, 1.0))

        # Scale forward throttle smoothly with center clearance and steering sharpness
        clearance_scale = float(np.clip(free_center, 0.0, 1.0))
        turn_slowdown = 1.0 - 0.35 * abs(steer)
        throttle = cfg.min_throttle + (cfg.max_throttle - cfg.min_throttle) * clearance_scale * turn_slowdown
        throttle = float(np.clip(throttle, cfg.min_throttle, cfg.max_throttle))

        if steer <= -0.18:
            action = "VEER_LEFT"
            action_4class = "VEER_LEFT"
        elif steer >= 0.18:
            action = "VEER_RIGHT"
            action_4class = "VEER_RIGHT"
        else:
            action = "FORWARD"
            action_4class = "FORWARD"

    # Differential drive mixing: steer > 0 (turn right) => left wheel faster than right wheel
    left_wheel = float(np.clip(throttle + steer, -1.0, 1.0))
    right_wheel = float(np.clip(throttle - steer, -1.0, 1.0))

    return SteeringDecision(
        action=action,
        action_4class=action_4class,
        throttle=throttle,
        steer=steer,
        left_wheel=left_wheel,
        right_wheel=right_wheel,
        free_left=free_left,
        free_center=free_center,
        free_right=free_right,
        free_danger=free_danger,
    )
