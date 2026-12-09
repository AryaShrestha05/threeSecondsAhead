"""Step 4 of the data path: hand examples to PyTorch in shuffled batches.

WHERE THIS FITS
    waymo_files.py  ->  waymo_scenes.py  ->  examples.py  ->  batches.py
                                                              (you are here)

WHAT A BATCH IS
    The model can't look at 27,000 cars at once, so it gets them in piles ("batches"),
    e.g. 256 cars at a time. Shuffling mixes the order every round, so the model
    learns driving, not the order of the files.

WHAT THE MODEL SEES PER CAR
    past        (B, 11, 3)  x, y, heading at each of the last 11 moments
    past_seen   (B, 11)     True where the car was actually seen
    future      (B, 30, 2)  where it really went (the answer it learns from)
    B = number of cars in the batch.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .examples import load_examples

# Which of the 5 numbers per moment the model sees: x, y, heading (columns 0, 1, 4).
# vx, vy (columns 2, 3) are left out: phone video won't have them.
INPUT_COLUMNS = [0, 1, 4]

# A car that moves less than this over the whole 4 s counts as parked.
PARKED_METRES = 0.5


def drop_parked_cars(data: dict) -> dict:
    """Keep only cars that moved at least PARKED_METRES over the 4 s (1 s before now + 3 s after).

    65% of the training cars are parked, but almost none of the test cars are,
    so parked cars would mostly teach the model "cars don't move".
    """
    # How far each car moved in the past second: from 1 s ago (first moment) to now (last).
    step_before = data["past"][:, 0, :2] - data["past"][:, -1, :2]  # (N, 2)
    moved_before = torch.from_numpy(step_before).norm(dim=1)  # (N,) metres

    # How far it moves in the next 3 s. Now is (0, 0), so that's the length of the end point.
    moved_after = torch.from_numpy(data["future"][:, -1]).norm(dim=1)  # (N,) metres

    # True for cars that moved enough.
    keep = (moved_before + moved_after >= PARKED_METRES).numpy()  # (N,)

    # Keep those rows in every array. array[keep] keeps the rows where keep is True.
    kept = {}
    for name, array in data.items():
        kept[name] = array[keep]
    return kept


def make_batches(
    example_files: list[Path], batch_size: int, shuffle: bool, drop_parked: bool = False, seed: int = 0
) -> DataLoader:
    """Load example files and return something you can loop over, batch by batch:

        for past, past_seen, future in make_batches(files, batch_size=256, shuffle=True):
            ...

    drop_parked: leave out parked cars. Use it for training only, never for testing.
    seed: a fixed number, so the shuffle order is the same every run.
    """
    data = load_examples(example_files)
    if drop_parked:
        data = drop_parked_cars(data)

    # Keep the 3 input columns, and turn numpy arrays into PyTorch tensors
    # (a tensor is PyTorch's version of a numpy array).
    past = torch.from_numpy(data["past"][:, :, INPUT_COLUMNS])  # (N, 11, 3)
    past_seen = torch.from_numpy(data["past_seen"])  # (N, 11)
    future = torch.from_numpy(data["future"])  # (N, 30, 2)

    # TensorDataset keeps car i's past, past_seen and future together.
    # DataLoader hands them out in shuffled batches.
    dataset = TensorDataset(past, past_seen, future)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
