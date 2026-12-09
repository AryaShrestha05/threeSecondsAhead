"""The model: reads one car's past second, guesses K possible paths for the next 3 s.

THE IDEA
    1. Embed:     each of the 11 past moments (x, y, heading) becomes a list of `width` numbers,
                  a richer description the model can learn to fill in ("fast", "turning", ...).
    2. Attention: every moment looks at every other moment and mixes in what's useful.
                  That's how "now" can compare itself with 1 s ago and work out speed and turning.
                  Moments the car wasn't seen are hidden.
    3. Summary:   take "now", which by then has gathered the whole past second.
    4. Outputs:   K paths of 30 (x, y) points, plus how likely each path is.

    Before training, the model's numbers ("weights") are random, so its guesses are junk.
    Training adjusts the weights until the guesses get good.

HOW A PYTORCH MODEL IS WRITTEN
    A model is a class. __init__ builds the parts (layers), forward() says how data flows
    through them. Calling model(past, past_seen) runs forward().
"""

from __future__ import annotations

import torch
from torch import nn

from ..data.batches import INPUT_COLUMNS
from ..data.examples import FUTURE_STEPS, PAST_STEPS

INPUT_SIZE = len(INPUT_COLUMNS)  # 3 numbers per moment: x, y, heading
POSITION_SCALE = 10.0  # metres. Networks learn best on numbers near -1..1, and positions reach ~75 m


class Predictor(nn.Module):
    """past (B, 11, 3), past_seen (B, 11)  ->  paths (B, K, 30, 2) in metres, likelihoods (B, K)."""

    def __init__(self, num_paths: int = 6, width: int = 64, num_layers: int = 2, num_heads: int = 4):
        """num_paths: K, how many paths to guess.  width: numbers used to describe each moment.
        num_layers: how many rounds of attention.  num_heads: how many separate "looks" per round.
        """
        super().__init__()  # required first line in every PyTorch model
        self.num_paths = num_paths

        # 1. Embed: a Linear layer turns 3 numbers into `width` numbers, using learned weights.
        self.embed = nn.Linear(INPUT_SIZE, width)
        # One learned list of `width` numbers per moment, added on, so the model knows the order.
        # nn.Parameter marks it as something training is allowed to adjust.
        self.moment_tag = nn.Parameter(torch.zeros(PAST_STEPS, width))

        # 2. Attention: PyTorch's ready-made transformer layer, stacked num_layers times.
        one_layer = nn.TransformerEncoderLayer(width, num_heads, dim_feedforward=4 * width, batch_first=True)
        self.attention = nn.TransformerEncoder(one_layer, num_layers, enable_nested_tensor=False)

        # 4. Outputs, both read from the summary of the past second.
        self.to_paths = nn.Linear(width, num_paths * FUTURE_STEPS * 2)  # K paths x 30 points x (x, y)
        self.to_likelihoods = nn.Linear(width, num_paths)  # one score per path

    def forward(self, past: torch.Tensor, past_seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = past.shape[0]  # B, how many cars

        # Shrink x and y so they're around -1..1. Heading (radians) is already small.
        scale = past.new_tensor([POSITION_SCALE, POSITION_SCALE, 1.0])  # (3,)
        scaled_past = past / scale  # (B, 11, 3)

        # 1. Embed each moment, and add its moment tag.
        moments = self.embed(scaled_past) + self.moment_tag  # (B, 11, width)

        # 2. Attention. It needs a list of moments to HIDE, which is the opposite of past_seen.
        # `~` flips True and False.
        hidden = ~past_seen  # (B, 11)
        mixed = self.attention(moments, src_key_padding_mask=hidden)  # (B, 11, width)

        # 3. Summary: "now" is the last moment (index -1).
        summary = mixed[:, -1]  # (B, width)

        # 4a. Paths: one long row of numbers, regrouped into K paths of 30 (x, y) points.
        # .view() regroups the same numbers into a new shape (nothing is copied or changed).
        flat_paths = self.to_paths(summary)  # (B, K * 30 * 2)
        paths = flat_paths.view(batch_size, self.num_paths, FUTURE_STEPS, 2)  # (B, K, 30, 2)
        paths = paths * POSITION_SCALE  # back to metres

        # 4b. Likelihoods: softmax turns K raw scores into percentages that add up to 1 (100%).
        scores = self.to_likelihoods(summary)  # (B, K)
        likelihoods = scores.softmax(dim=-1)  # (B, K)
        return paths, likelihoods
