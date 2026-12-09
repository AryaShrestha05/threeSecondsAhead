"""Tests for the model: shapes come out right, and unseen moments really are ignored."""

import torch

from three_seconds_ahead.model import Predictor


def test_output_shapes_and_likelihoods():
    torch.manual_seed(0)  # same random weights every run
    model = Predictor(num_paths=6)
    past = torch.randn(4, 11, 3)  # 4 cars, random numbers
    past_seen = torch.ones(4, 11, dtype=torch.bool)
    past_seen[0, :5] = False  # car 0 wasn't seen for its first 5 moments

    paths, likelihoods = model(past, past_seen)

    assert paths.shape == (4, 6, 30, 2)  # 4 cars, 6 paths, 30 points, (x, y)
    assert likelihoods.shape == (4, 6)
    assert torch.allclose(likelihoods.sum(dim=1), torch.ones(4))  # each car's add up to 100%
    assert torch.isfinite(paths).all()  # no NaN or infinity


def test_unseen_moments_are_ignored():
    torch.manual_seed(0)
    model = Predictor().eval()  # eval() switches off training-only randomness
    past = torch.randn(1, 11, 3)
    past_seen = torch.ones(1, 11, dtype=torch.bool)
    past_seen[0, :3] = False  # first 3 moments not seen

    # Put junk (999) into the unseen moments: the prediction must not change.
    paths_before, _ = model(past, past_seen)
    past[0, :3] = 999.0
    paths_after, _ = model(past, past_seen)

    assert torch.allclose(paths_before, paths_after)
