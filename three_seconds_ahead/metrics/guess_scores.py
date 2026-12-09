"""Scores: how many metres off were the guesses?

WHERE THIS FITS
    simple_guessers.py or predictor.py  ->  guesses  ->  guess_scores.py  ->  RESULTS.md

READ IN THIS ORDER
    displacement_errors (the distance at every point)  ->  min_ade, min_fde, miss_rate  ->  evaluate

Shapes used throughout:
    guesses:      (N, K, T, 2)  N cars, K guessed paths each, T = 30 time steps, (x, y)
    real_future:  (N, T, 2)     where each car really went

A model may give K guesses per car (ours will give K = 6). We score each car by
its BEST guess, which is what the "min" in minADE / minFDE means. The physics
baselines give K = 1, so for them "best of 1" is just their only guess.

    minADE@K  average displacement error: for each car, take the guess whose
              average distance from the real path (over all T steps) is
              smallest; then average that over all N cars. Unit: metres.
    minFDE@K  final displacement error: same, but only the distance at the
              LAST step (t = 3.0 s). Unit: metres.
    MR@K      miss rate: fraction of cars whose best final-step distance is
              more than MISS_THRESHOLD metres. Unit: 0..1.

Note: minADE and minFDE each pick their own best guess (Argoverse convention),
so the best guess for ADE may differ from the best guess for FDE.

If `k` is given, use only the first k guesses (guesses are sorted from most
to least confident).
"""

from __future__ import annotations

import numpy as np

# A guess that ends more than 2 metres from where the car really ended counts as a "miss".
MISS_THRESHOLD = 2.0  # metres; Argoverse uses 2 m


def displacement_errors(guesses: np.ndarray, real_future: np.ndarray, k: int | None = None) -> np.ndarray:
    """For every car, every guess and every time step: how many metres was the guess off?

    guesses (N, K, T, 2) and real_future (N, T, 2) go in; distances (N, K, T) come out.
    """
    # Step 1: check the arrays have the shapes we expect.
    # If they don't, numpy might still "make it work" and give silently wrong numbers,
    # so we stop with a clear error message instead.
    guesses_have_4_axes = guesses.ndim == 4                            # (N, K, T, 2)
    real_has_3_axes = real_future.ndim == 3                            # (N, T, 2)
    real_points_are_xy = real_future.shape[-1] == 2                    # last axis is (x, y)
    same_number_of_cars = guesses.shape[0] == real_future.shape[0]     # both have N cars
    same_steps_and_xy = guesses.shape[2:] == real_future.shape[1:]     # both end in (T, 2)
    shapes_ok = (
        guesses_have_4_axes and real_has_3_axes and real_points_are_xy
        and same_number_of_cars and same_steps_and_xy
    )
    if not shapes_ok:
        raise ValueError(
            f"expected guesses (N, K, T, 2) and real_future (N, T, 2), got {guesses.shape} and {real_future.shape}"
        )

    # Step 2: if asked, keep only the first k guesses (the k most confident ones).
    if k is not None:
        num_guesses = guesses.shape[1]
        if k < 1 or k > num_guesses:
            raise ValueError(f"k must be in 1..{num_guesses}, got {k}")
        guesses = guesses[:, :k]  # all cars, guesses 0..k-1

    # Step 3: line the real path up with every guess.
    # real_future has no "guess" axis. Adding one with None turns (N, T, 2) into (N, 1, T, 2).
    # numpy then reuses that one real path for all K guesses ("broadcasting").
    real_for_every_guess = real_future[:, None]  # (N, 1, T, 2)

    # Step 4: the gap between guess and reality at each point, as (dx, dy).
    gaps = guesses - real_for_every_guess  # (N, K, T, 2)

    # Step 5: turn each (dx, dy) into a distance in metres: sqrt(dx**2 + dy**2).
    # axis=-1 means "do it along the last axis", i.e. combine the x and y.
    distances = np.linalg.norm(gaps, axis=-1)  # (N, K, T)
    return distances


def min_ade(guesses: np.ndarray, real_future: np.ndarray, k: int | None = None) -> float:
    """minADE: how far off the best guess is, on average over the whole 3 seconds. Metres."""
    distances = displacement_errors(guesses, real_future, k)  # (N, K, T)
    average_over_time = distances.mean(axis=2)         # (N, K)  each guess's average error
    best_guess_per_car = average_over_time.min(axis=1)  # (N,)    keep each car's best guess
    average_over_cars = best_guess_per_car.mean()      # one number for the whole dataset
    return float(average_over_cars)


def min_fde(guesses: np.ndarray, real_future: np.ndarray, k: int | None = None) -> float:
    """minFDE: how far off the best guess is at the very end (t = 3 s). Metres."""
    distances = displacement_errors(guesses, real_future, k)  # (N, K, T)
    final_step = distances[:, :, -1]                   # (N, K)  -1 = the last time step
    best_guess_per_car = final_step.min(axis=1)        # (N,)
    average_over_cars = best_guess_per_car.mean()
    return float(average_over_cars)


def miss_rate(
    guesses: np.ndarray, real_future: np.ndarray, k: int | None = None, threshold: float = MISS_THRESHOLD
) -> float:
    """Miss rate: the fraction of cars (0 to 1) whose best guess ends more than `threshold` metres off."""
    distances = displacement_errors(guesses, real_future, k)  # (N, K, T)
    final_step = distances[:, :, -1]                   # (N, K)
    best_guess_per_car = final_step.min(axis=1)        # (N,)
    missed = best_guess_per_car > threshold            # (N,) True / False for each car
    # The mean of True/False values is the fraction that are True (True counts as 1, False as 0).
    return float(missed.mean())


def evaluate(guesses: np.ndarray, real_future: np.ndarray, k: int | None = None) -> dict[str, float]:
    """All three scores at once, e.g. {"minADE": 1.97, "minFDE": 5.36, "MR": 0.77}."""
    return {
        "minADE": min_ade(guesses, real_future, k),
        "minFDE": min_fde(guesses, real_future, k),
        "MR": miss_rate(guesses, real_future, k),
    }
