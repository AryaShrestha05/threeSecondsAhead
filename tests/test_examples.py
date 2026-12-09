"""Tests for turning Waymo positions into the car's own point of view."""

import numpy as np

from three_seconds_ahead.data.examples import to_car_view, wrap_angle


def test_wrap_angle_stays_in_minus_pi_to_pi():
    # Turning 270 degrees left is the same direction as 90 degrees right, and vice versa.
    # wrap_angle should always give the short way round, between -180 and +180 degrees.
    angles = [0.0, 3 * np.pi / 2, -3 * np.pi / 2]
    expected = [0.0, -np.pi / 2, np.pi / 2]
    np.testing.assert_allclose(wrap_angle(angles), expected)


def test_target_frame_puts_target_at_origin_facing_x():
    # A car at (10, 5) on the world map, facing north (world +y, which is 90 degrees = pi/2).
    origin = np.array([10.0, 5.0])
    car_heading = np.pi / 2
    # Two points: the car itself, and a spot 2 m in front of it (further north).
    xy = np.array([[10.0, 5.0], [10.0, 7.0]])
    velocity = np.array([[0.0, 3.0], [0.0, 3.0]])  # moving north at 3 m/s
    heading = np.full(2, car_heading)  # both facing north
    seen = np.ones(2, bool)  # both points were seen

    numbers = to_car_view(xy, velocity, heading, seen, origin, car_heading)  # (2, 5): x, y, vx, vy, heading

    # In the car's own view, it sits at (0, 0) facing +x, so "2 m in front" is (2, 0),
    # "moving forward at 3 m/s" is velocity (3, 0), and its heading is 0.
    expected = [[0, 0, 3, 0, 0], [2, 0, 3, 0, 0]]
    np.testing.assert_allclose(numbers, expected, atol=1e-12)  # atol: allow tiny rounding errors


def test_target_frame_zeroes_invalid_steps():
    # Time steps marked invalid (no measurement) must come out as all zeros, not junk.
    seen = np.array([True, False])
    numbers = to_car_view(np.ones((2, 2)), np.ones((2, 2)), np.ones(2), seen, np.zeros(2), 0.0)
    assert (numbers[1] == 0).all()
