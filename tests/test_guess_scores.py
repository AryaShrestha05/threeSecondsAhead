"""Tests for the scoring functions, using tiny examples small enough to check by hand.

Run with: uv run pytest
Each function whose name starts with test_ is one check. pytest runs them all
and reports any whose `assert` is False.
"""

import numpy as np
import pytest

from three_seconds_ahead.metrics import displacement_errors, evaluate, min_ade, min_fde, miss_rate


def two_guesses():
    """One car, two guesses, three time steps.

    The real car drives along the x axis: (1, 0) -> (2, 0) -> (3, 0).
    Guess 0 runs parallel, 1 metre to the side the whole time.
    Guess 1 is perfect for two steps, then ends 3 metres off.
    """
    real_future = np.array([[[1.0, 0], [2, 0], [3, 0]]])  # (1 car, 3 steps, xy)
    guesses = np.array([[
        [[1.0, 1], [2, 1], [3, 1]],  # guess 0
        [[1.0, 0], [2, 0], [3, 3]],  # guess 1
    ]])  # (1 car, 2 guesses, 3 steps, xy)
    return guesses, real_future


def test_displacement_errors_hand_computed():
    # Guess 0 is 1 m off at every step; guess 1 is 0, 0, then 3 m off.
    guesses, real_future = two_guesses()
    np.testing.assert_allclose(displacement_errors(guesses, real_future), [[[1, 1, 1], [0, 0, 3]]])


def test_min_ade_and_fde_pick_their_own_best_guess():
    guesses, real_future = two_guesses()
    # Average error: guess 0 = (1+1+1)/3 = 1.0, guess 1 = (0+0+3)/3 = 1.0. Best = 1.0.
    assert min_ade(guesses, real_future) == pytest.approx(1.0)
    # Final error: guess 0 = 1, guess 1 = 3. Best = 1.0.
    assert min_fde(guesses, real_future) == pytest.approx(1.0)


def test_k_keeps_only_the_first_guesses():
    guesses, real_future = two_guesses()
    # k=1 keeps only guess 0, which ends 1 m off.
    assert min_fde(guesses, real_future, k=1) == pytest.approx(1.0)
    # Swap the guess order ([::-1] reverses an axis): now k=1 keeps the guess that ends 3 m off.
    guesses_flipped = guesses[:, ::-1]
    assert min_fde(guesses_flipped, real_future, k=1) == pytest.approx(3.0)


def test_miss_rate_counts_cars_over_threshold():
    # 4 cars whose real path is all zeros, and one guess each that is perfect
    # except at the last step, where it is off by 0.5, 1.9, 2.1 and 10 metres.
    real_future = np.zeros((4, 3, 2))
    guesses = np.zeros((4, 1, 3, 2))
    guesses[:, 0, -1, 0] = [0.5, 1.9, 2.1, 10.0]
    # Two of the four are more than 2 m off, so the miss rate is 2/4 = 0.5.
    assert miss_rate(guesses, real_future) == pytest.approx(0.5)
    assert evaluate(guesses, real_future)["MR"] == pytest.approx(0.5)


def test_perfect_guess_scores_zero():
    # If the guess IS the real path, every score must be exactly 0.
    real_future = np.random.default_rng(0).normal(size=(5, 30, 2))  # 5 random paths
    perfect_guess = real_future[:, None]  # add the guess axis: (5, 1, 30, 2)
    assert evaluate(perfect_guess, real_future) == {"minADE": 0.0, "minFDE": 0.0, "MR": 0.0}


# parametrize runs the same test once per line below, with different inputs.
@pytest.mark.parametrize("guesses_shape, real_shape", [
    ((2, 1, 30, 2), (3, 30, 2)),  # 2 cars of guesses but 3 real cars
    ((2, 1, 30, 2), (2, 29, 2)),  # 30 guessed steps but 29 real steps
    ((2, 30, 2), (2, 30, 2)),     # guesses are missing the K (guess) axis
])
def test_bad_shapes_raise(guesses_shape, real_shape):
    # Mismatched shapes must stop with a ValueError, not quietly give a wrong score.
    with pytest.raises(ValueError):
        displacement_errors(np.zeros(guesses_shape), np.zeros(real_shape))


@pytest.mark.parametrize("k", [0, 3])
def test_bad_k_raises(k):
    # There are only 2 guesses, so k must be 1 or 2.
    guesses, real_future = two_guesses()
    with pytest.raises(ValueError):
        displacement_errors(guesses, real_future, k=k)
