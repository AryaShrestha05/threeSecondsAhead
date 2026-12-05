"""Physics baselines. Both use only past positions and headings (no Waymo
velocity field), so they also apply to tracks estimated from dashcam video.

Input:  hist (N, 11, 5) target-frame features, hist_valid (N, 11)
Output: (N, 1, 30, 2) predicted future xy (one mode, K = 1)
"""

from __future__ import annotations

import numpy as np

from ..data.make_examples import DT, FUT_LEN, wrap_angle


def _last_two_valid(hist_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index of the latest valid frame, the previous valid frame, and whether a previous one exists."""
    n, t = hist_valid.shape
    steps = np.arange(t)
    cur = np.where(hist_valid, steps, -1).max(axis=1)
    before = hist_valid & (steps[None, :] < cur[:, None])
    prev = np.where(before, steps, -1).max(axis=1)
    has_prev = prev >= 0
    return cur, np.where(has_prev, prev, cur), has_prev


def _motion_state(hist: np.ndarray, hist_valid: np.ndarray):
    rows = np.arange(len(hist))
    cur, prev, has_prev = _last_two_valid(hist_valid)
    gap = np.maximum(cur - prev, 1) * DT
    pos = hist[rows, cur, :2]
    vel = np.where(has_prev[:, None], (pos - hist[rows, prev, :2]) / gap[:, None], 0.0)
    yaw_rate = np.where(has_prev, wrap_angle(hist[rows, cur, 4] - hist[rows, prev, 4]) / gap, 0.0)
    return pos, vel, hist[rows, cur, 4], yaw_rate


def _horizon() -> np.ndarray:
    return DT * np.arange(1, FUT_LEN + 1)


def constant_velocity(hist: np.ndarray, hist_valid: np.ndarray) -> np.ndarray:
    pos, vel, _, _ = _motion_state(hist, hist_valid)
    t = _horizon()
    pred = pos[:, None, :] + vel[:, None, :] * t[None, :, None]
    return pred[:, None].astype(np.float32)


def constant_turn_rate(
    hist: np.ndarray,
    hist_valid: np.ndarray,
    min_speed_for_course: float = 1.0,
    max_yaw_rate: float = 1.0,
) -> np.ndarray:
    """Constant turn rate and velocity (CTRV) rollout.

    Speed comes from the last position difference; turn rate from the last
    heading difference (clipped to +-max_yaw_rate rad/s). Direction of travel
    is the velocity direction, or the box heading when nearly stopped.
    """
    pos, vel, heading, yaw_rate = _motion_state(hist, hist_valid)
    speed = np.linalg.norm(vel, axis=-1)
    course = np.where(speed > min_speed_for_course, np.arctan2(vel[:, 1], vel[:, 0]), heading)
    w = np.clip(yaw_rate, -max_yaw_rate, max_yaw_rate)[:, None]
    t = _horizon()[None, :]
    th0 = course[:, None]
    v = speed[:, None]

    straight = np.abs(w) < 1e-4
    w_safe = np.where(straight, 1.0, w)
    dx = np.where(straight, v * np.cos(th0) * t, v / w_safe * (np.sin(th0 + w_safe * t) - np.sin(th0)))
    dy = np.where(straight, v * np.sin(th0) * t, v / w_safe * (np.cos(th0) - np.cos(th0 + w_safe * t)))
    pred = pos[:, None, :] + np.stack([dx, dy], axis=-1)
    return pred[:, None].astype(np.float32)


BASELINES = {
    "Constant velocity": constant_velocity,
    "Constant turn rate (CTRV)": constant_turn_rate,
}
