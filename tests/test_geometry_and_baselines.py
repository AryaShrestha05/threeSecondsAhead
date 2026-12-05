"""Tests for the coordinate maths, the two simple guessers, and the Waymo file reader.

Run with: uv run pytest
"""

import numpy as np
import pytest

from three_seconds_ahead.baselines import constant_turn_rate, constant_velocity
from three_seconds_ahead.data.make_examples import DT, HIST_LEN, to_target_frame, wrap_angle
from three_seconds_ahead.data.waymo_file_reader import read_tfrecord, write_tfrecord
from three_seconds_ahead.metrics import min_fde

# ---------------------------------------------------------------- angles and coordinates


def test_wrap_angle_stays_in_minus_pi_to_pi():
    # Turning 270 degrees left is the same direction as 90 degrees right, and vice versa.
    # wrap_angle should always give the short way round, between -180 and +180 degrees.
    angles = [0.0, 3 * np.pi / 2, -3 * np.pi / 2]
    expected = [0.0, -np.pi / 2, np.pi / 2]
    np.testing.assert_allclose(wrap_angle(angles), expected)


def test_target_frame_puts_target_at_origin_facing_x():
    # A car at (10, 5) on the world map, facing north (world +y, which is 90 degrees = pi/2).
    origin = np.array([10.0, 5.0])
    yaw = np.pi / 2
    # Two points: the car itself, and a spot 2 m in front of it (further north).
    xy = np.array([[10.0, 5.0], [10.0, 7.0]])
    vel = np.array([[0.0, 3.0], [0.0, 3.0]])  # moving north at 3 m/s
    heading = np.full(2, yaw)                 # both facing north
    valid = np.ones(2, bool)                  # both points are real measurements

    feats = to_target_frame(xy, vel, heading, valid, origin, yaw)  # (2, 5): x, y, vx, vy, heading

    # In the car's own view, it sits at (0, 0) facing +x, so "2 m in front" is (2, 0),
    # "moving forward at 3 m/s" is velocity (3, 0), and its heading is 0.
    expected = [[0, 0, 3, 0, 0], [2, 0, 3, 0, 0]]
    np.testing.assert_allclose(feats, expected, atol=1e-12)  # atol: allow tiny rounding errors


def test_target_frame_zeroes_invalid_steps():
    # Time steps marked invalid (no measurement) must come out as all zeros, not junk.
    valid = np.array([True, False])
    feats = to_target_frame(np.ones((2, 2)), np.ones((2, 2)), np.ones(2), valid, np.zeros(2), 0.0)
    assert (feats[1] == 0).all()


# ---------------------------------------------------------------- the two simple guessers


def circle_history(speed: float, yaw_rate: float) -> np.ndarray:
    """A car driving round a circle for 1 second, ending at (0, 0) facing +x. Shape (1, 11, 5).

    speed is in m/s, yaw_rate is how fast it turns, in radians per second.
    """
    t = DT * np.arange(-(HIST_LEN - 1), 1)  # the 11 moments: -1.0, -0.9, ..., 0.0 seconds
    heading = yaw_rate * t                  # which way the car faces at each moment
    radius = speed / yaw_rate               # size of the circle it drives on
    x = radius * np.sin(heading)
    y = radius * (1 - np.cos(heading))
    feats = np.zeros((1, HIST_LEN, 5))
    feats[0, :, 0] = x
    feats[0, :, 1] = y
    feats[0, :, 4] = heading
    return feats


def test_constant_velocity_is_exact_on_a_straight_line():
    # A car that drove straight along +x at 2 m/s for the past second.
    hist = np.zeros((1, HIST_LEN, 5))
    hist[0, :, 0] = 2.0 * DT * np.arange(-(HIST_LEN - 1), 1)  # x = -2.0, -1.8, ..., 0.0
    valid = np.ones((1, HIST_LEN), bool)

    pred = constant_velocity(hist, valid)  # (1 car, 1 guess, 30 steps, xy)

    # After 3 more seconds at 2 m/s it should be at x = 6, y = 0.
    np.testing.assert_allclose(pred[0, 0, -1], [6.0, 0.0], atol=1e-5)
    # On a straight line the turning guesser has nothing to turn by, so it must agree.
    np.testing.assert_allclose(constant_turn_rate(hist, valid), pred, atol=1e-5)


def test_turn_rate_beats_velocity_on_a_circle():
    # A car going round a roundabout: 7 m/s, turning 0.35 rad (about 20 degrees) per second.
    speed, yaw_rate = 7.0, 0.35
    hist = circle_history(speed, yaw_rate)
    valid = np.ones((1, HIST_LEN), bool)

    # Where it really goes: it keeps driving round the same circle for 3 more seconds.
    t = DT * np.arange(1, 31)  # 0.1, 0.2, ..., 3.0 seconds
    radius = speed / yaw_rate
    fut_x = radius * np.sin(yaw_rate * t)
    fut_y = radius * (1 - np.cos(yaw_rate * t))
    fut = np.stack([fut_x, fut_y], axis=-1)[None]  # (1 car, 30 steps, xy)

    # The turning guesser should land close; the straight-line guesser flies off the curve.
    # Not exactly 0: the turning guesser takes its direction from the line between the
    # last two points, which lags the car's true heading by half a step.
    assert min_fde(constant_turn_rate(hist, valid), fut) < 0.5
    assert min_fde(constant_velocity(hist, valid), fut) > 3.0


def test_guessers_skip_missing_frames():
    # A car moving +x at 1 m/s, but one moment (index 9) wasn't measured and holds junk.
    hist = np.zeros((1, HIST_LEN, 5))
    hist[0, :, 0] = DT * np.arange(-(HIST_LEN - 1), 1)
    hist[0, 9] = 99.0
    valid = np.ones((1, HIST_LEN), bool)
    valid[0, 9] = False  # mark it as missing

    # The guesser must ignore the junk and still find 1 m/s: 3 m ahead after 3 s.
    pred = constant_velocity(hist, valid)
    np.testing.assert_allclose(pred[0, 0, -1], [3.0, 0.0], atol=1e-5)


# ---------------------------------------------------------------- Waymo file reader


def test_tfrecord_round_trip(tmp_path):
    # Write some records to a file, read them back, and check nothing changed.
    # tmp_path is a throwaway folder pytest creates for each test.
    records = [b"", b"hello", bytes(range(256)) * 10]  # empty, short, and long binary records
    write_tfrecord(tmp_path / "x.tfrecord", records)
    assert list(read_tfrecord(tmp_path / "x.tfrecord")) == records


def test_tfrecord_rejects_non_tfrecord(tmp_path):
    # A file that isn't a TFRecord must give a clear error, not garbage records.
    (tmp_path / "bad").write_bytes(b"definitely not a tfrecord")
    with pytest.raises(ValueError):
        list(read_tfrecord(tmp_path / "bad"))
