"""Scores for predicted trajectories: how far off were the guesses?

Shapes used throughout:
    pred: (N, K, T, 2)  N samples, K guessed futures each, T = 30 time steps, (x, y)
    gt:   (N, T, 2)     the real future ("ground truth"), one per sample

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

MISS_THRESHOLD = 2.0  # metres; Argoverse uses 2 m


def displacement_errors(pred: np.ndarray, gt: np.ndarray, k: int | None = None) -> np.ndarray:
    """Distance in metres between every guessed point and the real point.

    Args:
        pred: (N, K, T, 2) guessed positions.
        gt:   (N, T, 2) real positions.
        k:    if given, keep only the first k guesses.

    Returns:
        (N, K, T) distances (K becomes k if k is given).

    Raises:
        ValueError: if the shapes don't match the ones above, or k is not in 1..K.

    TODO(me): implement.
    Hints:
      - gt has no K axis. To subtract it from pred, give it one: gt[:, None]
        turns (N, T, 2) into (N, 1, T, 2), and numpy repeats it across K
        (this repeating is called "broadcasting").
      - Distance between two points = length of their difference vector.
        np.linalg.norm(..., axis=-1) takes the length along the last axis (x, y).
      - Check shapes first and raise a clear error. A wrong shape that silently
        broadcasts is the most common metric bug.
    """
    raise NotImplementedError("TODO(me)")


def min_ade(pred: np.ndarray, gt: np.ndarray, k: int | None = None) -> float:
    """minADE@K in metres. pred (N, K, T, 2), gt (N, T, 2) -> float.

    TODO(me): implement using displacement_errors.
    Hint: three reductions, in this order: average over T, best over K, average over N.
          Watch which axis each one is; after each reduction the shape shrinks.
    """
    raise NotImplementedError("TODO(me)")


def min_fde(pred: np.ndarray, gt: np.ndarray, k: int | None = None) -> float:
    """minFDE@K in metres. pred (N, K, T, 2), gt (N, T, 2) -> float.

    TODO(me): implement using displacement_errors.
    Hint: the last time step is index -1 on the T axis.
    """
    raise NotImplementedError("TODO(me)")


def miss_rate(
    pred: np.ndarray, gt: np.ndarray, k: int | None = None, threshold: float = MISS_THRESHOLD
) -> float:
    """MR@K, a fraction between 0 and 1. pred (N, K, T, 2), gt (N, T, 2) -> float.

    TODO(me): implement using displacement_errors.
    Hint: comparing an array to a number gives an array of True/False,
          and the mean of True/False values is the fraction that are True.
    """
    raise NotImplementedError("TODO(me)")


def evaluate(pred: np.ndarray, gt: np.ndarray, k: int | None = None) -> dict[str, float]:
    """All three scores at once: {"minADE": ..., "minFDE": ..., "MR": ...}.

    TODO(me): implement (one line once the three above work).
    """
    raise NotImplementedError("TODO(me)")
