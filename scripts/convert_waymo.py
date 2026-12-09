"""Turn every downloaded Waymo file in data/waymo/raw/ into an example file.

    uv run python scripts/convert_waymo.py

The test file (validation 00000) -> data/waymo/examples/, using only Waymo's chosen cars,
so test scores stay comparable with RESULTS.md.
Every other file -> data/waymo/examples/train/, using every valid vehicle (more to learn from).
Each Waymo file holds different scenes, so no test scene ends up in training.
Files that were already converted are skipped.
"""

from __future__ import annotations

from pathlib import Path

from three_seconds_ahead.data.examples import convert_waymo_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data/waymo/raw"
TEST_DIR = PROJECT_ROOT / "data/waymo/examples"
TRAIN_DIR = PROJECT_ROOT / "data/waymo/examples/train"

# The one file we test on. Never train on it.
TEST_FILES = {"validation.tfrecord-00000-of-00150"}


def main() -> None:
    # Waymo names its files like "validation.tfrecord-00003-of-00150".
    waymo_files = sorted(RAW_DIR.glob("*.tfrecord-*"))
    if not waymo_files:
        print(f"No Waymo files found in {RAW_DIR}")
        return

    for waymo_file in waymo_files:
        # "validation.tfrecord-00003-of-00150" -> split "validation", number "00003"
        split, rest = waymo_file.name.split(".tfrecord-")
        number = rest.split("-")[0]

        # Test file: Waymo's chosen cars only. Training files: every valid car.
        if waymo_file.name in TEST_FILES:
            example_file = TEST_DIR / f"{split}-{number}.npz"
            which = "chosen"
        else:
            example_file = TRAIN_DIR / f"{split}-{number}.npz"
            which = "all"

        if example_file.exists():
            print(f"skip    {waymo_file.name} (already converted)")
            continue

        num_examples = convert_waymo_file(waymo_file, example_file, which=which)
        print(f"wrote   {example_file.relative_to(PROJECT_ROOT)}: {num_examples} examples")


if __name__ == "__main__":
    main()
