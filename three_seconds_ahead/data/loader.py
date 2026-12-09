"""Feed converted Waymo examples to PyTorch in shuffled batches."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .make_examples import load_shards

# Which of the 5 numbers per moment the model sees: x, y, heading.
# vx, vy (columns 2, 3) are left out: phone video won't have them.
INPUT_COLUMNS = [0, 1, 4]

# A car that moves less than this over the whole 4 s counts as parked.
PARKED_METRES = 0.5


def make_loader(
    paths: list[Path], batch_size: int, shuffle: bool, drop_parked: bool = False, seed: int = 0
) -> DataLoader:
    """Batches of (past, past_seen, future) for the target car only.

    past       (B, 11, 3)  x, y, heading at each past moment
    past_seen  (B, 11)     True where the car was actually seen
    future     (B, 30, 2)  where it really went

    drop_parked: leave out cars that never move. Use for training only: 65% of the
    training cars are parked, but almost none of the test cars are.
    """
    data = load_shards(paths)

    if drop_parked:
        # How far the car moved in the past second, and in the next 3 s.
        moved_before = torch.from_numpy(data["hist"][:, 0, :2] - data["hist"][:, -1, :2]).norm(dim=1)  # (N,)
        moved_after = torch.from_numpy(data["fut"][:, -1]).norm(dim=1)  # (N,)
        # Keep a car if it moved at least PARKED_METRES over all 4 s.
        keep = (moved_before + moved_after >= PARKED_METRES).numpy()  # (N,)
        data = {name: array[keep] for name, array in data.items()}

    # Pick the 3 input columns and turn numpy arrays into PyTorch tensors.
    past = torch.from_numpy(data["hist"][:, :, INPUT_COLUMNS])  # (N, 11, 3)
    past_seen = torch.from_numpy(data["hist_valid"])  # (N, 11)
    future = torch.from_numpy(data["fut"])  # (N, 30, 2)

    # A fixed seed makes the shuffle order the same every run.
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(past, past_seen, future)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
