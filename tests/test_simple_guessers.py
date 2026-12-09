"""Tests for the two simple guessers.

Run with: uv run pytest
"""

import numpy as np

from three_seconds_ahead.baselines import constant_turn_rate, constant_velocity
from three_seconds_ahead.data.examples import PAST_STEPS, STEP_SECONDS
from three_seconds_ahead.metrics import min_fde


def circle_past(speed: float, turn_rate: float) -> np.ndarray:
    """A car driving round a circle for 1 second, ending at (0, 0) facing +x. Shape (1, 11, 5).

    speed is in m/s, turn_rate is how fast it turns, in radians per second.
    """
    t = STEP_SECONDS * np.arange(-(PAST_STEPS - 1), 1)  # the 11 moments: -1.0, -0.9, ..., 0.0 seconds
    heading = turn_rate * t  # which way the car faces at each moment
    radius = speed / turn_rate  # size of the circle it drives on
    x = radius * np.sin(heading)
    y = radius * (1 - np.cos(heading))
    past = np.zeros((1, PAST_STEPS, 5))
    past[0, :, 0] = x
    past[0, :, 1] = y
    past[0, :, 4] = heading
    return past


def test_constant_velocity_is_exact_on_a_straight_line():
    # A car that drove straight along +x at 2 m/s for the past second.
    past = np.zeros((1, PAST_STEPS, 5))
    past[0, :, 0] = 2.0 * STEP_SECONDS * np.arange(-(PAST_STEPS - 1), 1)  # x = -2.0, -1.8, ..., 0.0
    seen = np.ones((1, PAST_STEPS), bool)

    guesses = constant_velocity(past, seen)  # (1 car, 1 guess, 30 steps, xy)

    # After 3 more seconds at 2 m/s it should be at x = 6, y = 0.
    np.testing.assert_allclose(guesses[0, 0, -1], [6.0, 0.0], atol=1e-5)
    # On a straight line the turning guesser has nothing to turn by, so it must agree.
    np.testing.assert_allclose(constant_turn_rate(past, seen), guesses, atol=1e-5)


def test_turn_rate_beats_velocity_on_a_circle():
    # A car going round a roundabout: 7 m/s, turning 0.35 rad (about 20 degrees) per second.
    speed, turn_rate = 7.0, 0.35
    past = circle_past(speed, turn_rate)
    seen = np.ones((1, PAST_STEPS), bool)

    # Where it really goes: it keeps driving round the same circle for 3 more seconds.
    t = STEP_SECONDS * np.arange(1, 31)  # 0.1, 0.2, ..., 3.0 seconds
    radius = speed / turn_rate
    future_x = radius * np.sin(turn_rate * t)
    future_y = radius * (1 - np.cos(turn_rate * t))
    future = np.stack([future_x, future_y], axis=-1)[None]  # (1 car, 30 steps, xy)

    # The turning guesser should land close; the straight-line guesser flies off the curve.
    # Not exactly 0: the turning guesser takes its direction from the line between the
    # last two points, which lags the car's true heading by half a step.
    assert min_fde(constant_turn_rate(past, seen), future) < 0.5
    assert min_fde(constant_velocity(past, seen), future) > 3.0


def test_guessers_skip_missing_frames():
    # A car moving +x at 1 m/s, but one moment (index 9) wasn't measured and holds junk.
    past = np.zeros((1, PAST_STEPS, 5))
    past[0, :, 0] = STEP_SECONDS * np.arange(-(PAST_STEPS - 1), 1)
    past[0, 9] = 99.0
    seen = np.ones((1, PAST_STEPS), bool)
    seen[0, 9] = False  # mark it as missing

    # The guesser must ignore the junk and still find 1 m/s: 3 m ahead after 3 s.
    guesses = constant_velocity(past, seen)
    np.testing.assert_allclose(guesses[0, 0, -1], [3.0, 0.0], atol=1e-5)
