"""Tests for continuous obstacle-avoidance steering policy derived from binary floor masks."""

from __future__ import annotations

import numpy as np

from floor_seg.config import SteeringConfig
from floor_seg.steering import compute_steering_from_mask


def test_clear_floor_drives_straight_forward() -> None:
    mask = np.zeros((288, 384), dtype=np.float32)
    mask[120:, :] = 1.0  # Open floor across entire lower half

    dec = compute_steering_from_mask(mask, SteeringConfig())
    assert dec.action == "FORWARD"
    assert dec.action_4class == "FORWARD"
    assert dec.throttle > 0.5
    assert abs(dec.steer) < 0.05
    assert abs(dec.left_wheel - dec.right_wheel) < 0.05


def test_obstacle_on_left_veers_right_while_moving_forward() -> None:
    mask = np.zeros((288, 384), dtype=np.float32)
    mask[120:, :] = 1.0
    mask[120:, :130] = 0.0  # Obstacle blocking lower-left column

    dec = compute_steering_from_mask(mask, SteeringConfig())
    assert dec.action == "VEER_RIGHT"
    assert dec.action_4class == "VEER_RIGHT"
    assert dec.throttle > 0.2
    assert dec.steer > 0.2
    assert dec.left_wheel > dec.right_wheel


def test_obstacle_on_right_veers_left_while_moving_forward() -> None:
    mask = np.zeros((288, 384), dtype=np.float32)
    mask[120:, :] = 1.0
    mask[120:, 254:] = 0.0  # Obstacle blocking lower-right column

    dec = compute_steering_from_mask(mask, SteeringConfig())
    assert dec.action == "VEER_LEFT"
    assert dec.action_4class == "VEER_LEFT"
    assert dec.throttle > 0.2
    assert dec.steer < -0.2
    assert dec.right_wheel > dec.left_wheel


def test_close_wall_in_danger_strip_triggers_stop_and_pivot() -> None:
    mask = np.zeros((288, 384), dtype=np.float32)
    # Right side slightly open farther back, but close front bumper strip completely blocked
    mask[144:230, 260:] = 1.0

    dec = compute_steering_from_mask(mask, SteeringConfig())
    assert dec.action_4class == "STOP"
    assert dec.action == "STOP_TURN_RIGHT"
    assert dec.throttle == 0.0
    assert dec.steer > 0.0
    assert abs(dec.left_wheel + dec.right_wheel) < 1e-5  # Pure pivot in place
