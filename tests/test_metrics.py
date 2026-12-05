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
    gt = np.array([[[1.0, 0], [2, 0], [3, 0]]])  # (1 car, 3 steps, xy)
    pred = np.array([[
        [[1.0, 1], [2, 1], [3, 1]],  # guess 0
        [[1.0, 0], [2, 0], [3, 3]],  # guess 1
    ]])  # (1 car, 2 guesses, 3 steps, xy)
    return pred, gt


def test_displacement_errors_hand_computed():
    # Guess 0 is 1 m off at every step; guess 1 is 0, 0, then 3 m off.
    pred, gt = two_guesses()
    np.testing.assert_allclose(displacement_errors(pred, gt), [[[1, 1, 1], [0, 0, 3]]])


def test_min_ade_and_fde_pick_their_own_best_guess():
    pred, gt = two_guesses()
    # Average error: guess 0 = (1+1+1)/3 = 1.0, guess 1 = (0+0+3)/3 = 1.0. Best = 1.0.
    assert min_ade(pred, gt) == pytest.approx(1.0)
    # Final error: guess 0 = 1, guess 1 = 3. Best = 1.0.
    assert min_fde(pred, gt) == pytest.approx(1.0)


def test_k_keeps_only_the_first_guesses():
    pred, gt = two_guesses()
    # k=1 keeps only guess 0, which ends 1 m off.
    assert min_fde(pred, gt, k=1) == pytest.approx(1.0)
    # Swap the guess order ([::-1] reverses an axis): now k=1 keeps the guess that ends 3 m off.
    pred_flipped = pred[:, ::-1]
    assert min_fde(pred_flipped, gt, k=1) == pytest.approx(3.0)


def test_miss_rate_counts_cars_over_threshold():
    # 4 cars whose real path is all zeros, and one guess each that is perfect
    # except at the last step, where it is off by 0.5, 1.9, 2.1 and 10 metres.
    gt = np.zeros((4, 3, 2))
    pred = np.zeros((4, 1, 3, 2))
    pred[:, 0, -1, 0] = [0.5, 1.9, 2.1, 10.0]
    # Two of the four are more than 2 m off, so the miss rate is 2/4 = 0.5.
    assert miss_rate(pred, gt) == pytest.approx(0.5)
    assert evaluate(pred, gt)["MR"] == pytest.approx(0.5)


def test_perfect_guess_scores_zero():
    # If the guess IS the real path, every score must be exactly 0.
    gt = np.random.default_rng(0).normal(size=(5, 30, 2))  # 5 random paths
    perfect_guess = gt[:, None]  # add the guess axis: (5, 1, 30, 2)
    assert evaluate(perfect_guess, gt) == {"minADE": 0.0, "minFDE": 0.0, "MR": 0.0}


# parametrize runs the same test once per line below, with different inputs.
@pytest.mark.parametrize("pred_shape, gt_shape", [
    ((2, 1, 30, 2), (3, 30, 2)),  # 2 cars of guesses but 3 real cars
    ((2, 1, 30, 2), (2, 29, 2)),  # 30 guessed steps but 29 real steps
    ((2, 30, 2), (2, 30, 2)),     # guesses are missing the K (guess) axis
])
def test_bad_shapes_raise(pred_shape, gt_shape):
    # Mismatched shapes must stop with a ValueError, not quietly give a wrong score.
    with pytest.raises(ValueError):
        displacement_errors(np.zeros(pred_shape), np.zeros(gt_shape))


@pytest.mark.parametrize("k", [0, 3])
def test_bad_k_raises(k):
    # There are only 2 guesses, so k must be 1 or 2.
    pred, gt = two_guesses()
    with pytest.raises(ValueError):
        displacement_errors(pred, gt, k=k)
