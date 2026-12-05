"""Convert every downloaded Waymo file in data/waymo/raw/ into example files.

    uv run python scripts/convert_waymo.py

The test file (validation 00000) -> data/waymo/examples/, using only Waymo's chosen cars,
so test scores stay comparable with RESULTS.md.
Every other file -> data/waymo/examples/train/, using every valid vehicle (more to learn from).
Each Waymo file holds different scenes, so no test scene ends up in training.
Files that were already converted are skipped.
"""

from __future__ import annotations

from pathlib import Path

from three_seconds_ahead.data.make_examples import convert_tfrecord

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data/waymo/raw"
TEST_DIR = PROJECT_ROOT / "data/waymo/examples"
TRAIN_DIR = PROJECT_ROOT / "data/waymo/examples/train"

# The one file we test on. Never train on it.
TEST_FILES = {"validation.tfrecord-00000-of-00150"}


def main() -> None:
    # Waymo names its files like "validation.tfrecord-00003-of-00150".
    raw_files = sorted(RAW_DIR.glob("*.tfrecord-*"))
    if not raw_files:
        print(f"No Waymo files found in {RAW_DIR}")
        return

    for raw_file in raw_files:
        # "validation.tfrecord-00003-of-00150" -> split "validation", number "00003"
        split, rest = raw_file.name.split(".tfrecord-")
        number = rest.split("-")[0]

        # Test file: Waymo's chosen cars only. Training files: every valid car.
        if raw_file.name in TEST_FILES:
            out_file = TEST_DIR / f"{split}-{number}.npz"
            targets = "predict"
        else:
            out_file = TRAIN_DIR / f"{split}-{number}.npz"
            targets = "all"

        if out_file.exists():
            print(f"skip    {raw_file.name} (already converted)")
            continue

        num_examples = convert_tfrecord(raw_file, out_file, targets=targets)
        print(f"wrote   {out_file.relative_to(PROJECT_ROOT)}: {num_examples} examples")


if __name__ == "__main__":
    main()
