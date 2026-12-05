"""Score the physics baselines on converted Waymo shards; prints a markdown table.

    uv run python scripts/eval_baselines.py                      # all validation shards
    uv run python scripts/eval_baselines.py --shards a.npz b.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from three_seconds_ahead.baselines import BASELINES
from three_seconds_ahead.data.make_examples import load_shards
from three_seconds_ahead.metrics import MISS_THRESHOLD, evaluate

# The project folder is two levels up from this file (scripts/eval_baselines.py -> project root).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# By default, use every converted validation file in data/waymo/examples/.
DEFAULT_SHARDS = sorted((PROJECT_ROOT / "data/waymo/examples").glob("validation-*.npz"))


def main() -> None:
    # Read the command-line options (only one: which shard files to use).
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, nargs="+", default=DEFAULT_SHARDS)
    args = parser.parse_args()

    # Load all the example cars from the shard files into one dictionary of arrays.
    data = load_shards(args.shards)
    num_cars = len(data["fut"])
    num_scenes = len(set(data["scenario_id"]))  # set() removes duplicates, so this counts unique scenes
    shard_names = ", ".join(shard.name for shard in args.shards)
    print(f"{num_cars} cars from {num_scenes} scenes, {len(args.shards)} shard(s): {shard_names}\n")

    # Print the table header in markdown, so it can be pasted straight into RESULTS.md.
    print(f"| Model | minADE (m) | minFDE (m) | MR@{MISS_THRESHOLD:g}m |")
    print("|---|---|---|---|")

    # Run each guesser on every car, score its guesses, print one table row.
    for name, guesser in BASELINES.items():
        guesses = guesser(data["hist"], data["hist_valid"])  # (N, 1, 30, 2)
        scores = evaluate(guesses, data["fut"])              # real future is (N, 30, 2)
        # :.2f = 2 decimals; :.1% = as a percentage with 1 decimal.
        print(f"| {name} | {scores['minADE']:.2f} | {scores['minFDE']:.2f} | {scores['MR']:.1%} |")


if __name__ == "__main__":
    main()
