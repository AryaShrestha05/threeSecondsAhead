"""Two simple guessers that every model must beat.

THE IDEA
    constant_velocity:  "keep going straight at the same speed"
    constant_turn_rate: "keep the same speed and keep turning at the same rate" (drive along a circle)

    Both look only at the car's last two seen moments. From those they work out its
    speed and how fast it's turning. Both use only positions and headings (not Waymo's
    speed readings), so they also work on positions measured from dashcam video.

IN AND OUT
    In:  past (N, 11, 5) [x, y, vx, vy, heading], past_seen (N, 11)
    Out: guesses (N, 1, 30, 2), one guessed path per car (K = 1)

READ IN THIS ORDER
    last_two_seen  ->  motion_now  ->  constant_velocity  ->  constant_turn_rate

TWO NUMPY TRICKS USED BELOW
    np.where(condition, a, b)   "a where the condition is True, b where it's False", for every car at once.
    array[cars, moments]        with cars = [0, 1, 2, ...] and moments = [10, 10, 9, ...],
                                picks car 0 at moment 10, car 1 at moment 10, car 2 at moment 9, ...
                                (one moment per car)
"""

from __future__ import annotations

import numpy as np

from ..data.examples import FUTURE_STEPS, STEP_SECONDS, wrap_angle


def last_two_seen(past_seen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each car: the latest seen moment, the seen moment before it, and whether there is one.

    past_seen (N, 11)  ->  latest (N,), previous (N,), has_previous (N,)
    If a car was seen only once, previous = latest.
    """
    moments = np.arange(past_seen.shape[1])  # (11,) 0, 1, ..., 10

    # Latest seen moment: the biggest moment number where seen is True (-1 marks "not seen").
    latest = np.where(past_seen, moments, -1).max(axis=1)  # (N,)

    # Previous seen moment: the same, but only looking at moments before the latest.
    before_latest = past_seen & (moments[None, :] < latest[:, None])  # (N, 11)
    previous = np.where(before_latest, moments, -1).max(axis=1)  # (N,)

    has_previous = previous >= 0
    previous = np.where(has_previous, previous, latest)
    return latest, previous, has_previous


def motion_now(past: np.ndarray, past_seen: np.ndarray):
    """Where each car is now, its velocity, heading and turn rate, from its last two seen moments.

    Returns position (N, 2), velocity (N, 2) m/s, heading (N,) rad, turn_rate (N,) rad/s.
    Cars seen only once get velocity 0 and turn rate 0.
    """
    cars = np.arange(len(past))  # (N,) used to pick one moment per car
    latest, previous, has_previous = last_two_seen(past_seen)
    seconds_between = np.maximum(latest - previous, 1) * STEP_SECONDS  # (N,)

    position = past[cars, latest, :2]  # (N, 2) each car's x, y at its own latest moment
    previous_position = past[cars, previous, :2]  # (N, 2)
    velocity = (position - previous_position) / seconds_between[:, None]  # (N, 2)
    velocity = np.where(has_previous[:, None], velocity, 0.0)

    heading = past[cars, latest, 4]  # (N,)
    previous_heading = past[cars, previous, 4]  # (N,)
    turn_rate = wrap_angle(heading - previous_heading) / seconds_between  # (N,)
    turn_rate = np.where(has_previous, turn_rate, 0.0)
    return position, velocity, heading, turn_rate


def future_times() -> np.ndarray:
    """0.1, 0.2, ..., 3.0 seconds  ->  (30,)"""
    return STEP_SECONDS * np.arange(1, FUTURE_STEPS + 1)


def constant_velocity(past: np.ndarray, past_seen: np.ndarray) -> np.ndarray:
    """Keep going straight at the same speed: position + velocity x time."""
    position, velocity, _, _ = motion_now(past, past_seen)
    times = future_times()  # (30,)
    path = position[:, None, :] + velocity[:, None, :] * times[None, :, None]  # (N, 30, 2)
    return path[:, None].astype(np.float32)  # (N, 1, 30, 2)


def constant_turn_rate(
    past: np.ndarray,
    past_seen: np.ndarray,
    min_speed_for_direction: float = 1.0,
    max_turn_rate: float = 1.0,
) -> np.ndarray:
    """Keep the same speed and keep turning at the same rate: drive along a circle.

    Direction of travel comes from the velocity, or from the heading when nearly stopped
    (a stopped car's velocity direction is just noise). Turn rate is capped at
    +-max_turn_rate rad/s so a noisy heading can't send the car spinning.
    """
    position, velocity, heading, turn_rate = motion_now(past, past_seen)
    speed = np.linalg.norm(velocity, axis=-1)  # (N,)
    velocity_direction = np.arctan2(velocity[:, 1], velocity[:, 0])  # (N,)
    direction = np.where(speed > min_speed_for_direction, velocity_direction, heading)  # (N,)
    turn_rate = np.clip(turn_rate, -max_turn_rate, max_turn_rate)

    # Columns so every car (N, 1) lines up with every future time (1, 30).
    times = future_times()[None, :]  # (1, 30)
    start_direction = direction[:, None]  # (N, 1)
    turn = turn_rate[:, None]  # (N, 1)
    speed = speed[:, None]  # (N, 1)

    # Driving along a circle: standard formulas. Turn rate ~0 would divide by 0,
    # so those cars use the straight-line formula instead.
    going_straight = np.abs(turn) < 1e-4  # (N, 1)
    safe_turn = np.where(going_straight, 1.0, turn)
    end_direction = start_direction + safe_turn * times  # (N, 30)

    dx_straight = speed * np.cos(start_direction) * times
    dy_straight = speed * np.sin(start_direction) * times
    dx_circle = speed / safe_turn * (np.sin(end_direction) - np.sin(start_direction))
    dy_circle = speed / safe_turn * (np.cos(start_direction) - np.cos(end_direction))
    dx = np.where(going_straight, dx_straight, dx_circle)  # (N, 30)
    dy = np.where(going_straight, dy_straight, dy_circle)  # (N, 30)

    path = position[:, None, :] + np.stack([dx, dy], axis=-1)  # (N, 30, 2)
    return path[:, None].astype(np.float32)  # (N, 1, 30, 2)


BASELINES = {
    "Constant velocity": constant_velocity,
    "Constant turn rate (CTRV)": constant_turn_rate,
}
