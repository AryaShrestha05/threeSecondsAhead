"""Score the simple guessers on the test examples; prints a markdown table for RESULTS.md.

    uv run python scripts/evaluate_baselines.py
    uv run python scripts/evaluate_baselines.py --examples a.npz b.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from three_seconds_ahead.baselines import BASELINES
from three_seconds_ahead.data.examples import load_examples
from three_seconds_ahead.metrics import MISS_THRESHOLD, evaluate

# The project folder is two levels up from this file (scripts/evaluate_baselines.py -> project root).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# By default, the test example files in data/waymo/examples/ (training files live in train/).
DEFAULT_EXAMPLES = sorted((PROJECT_ROOT / "data/waymo/examples").glob("validation-*.npz"))


def main() -> None:
    # Read the command-line options (only one: which example files to use).
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, nargs="+", default=DEFAULT_EXAMPLES)
    args = parser.parse_args()

    # Load all the example cars into one dictionary of arrays.
    data = load_examples(args.examples)
    num_cars = len(data["future"])
    num_scenes = len(set(data["scenario_id"]))  # set() removes duplicates, so this counts unique scenes
    file_names = ", ".join(path.name for path in args.examples)
    print(f"{num_cars} cars from {num_scenes} scenes, {len(args.examples)} file(s): {file_names}\n")

    # Print the table header in markdown, so it can be pasted straight into RESULTS.md.
    print(f"| Model | minADE (m) | minFDE (m) | MR@{MISS_THRESHOLD:g}m |")
    print("|---|---|---|---|")

    # Run each guesser on every car, score its guesses, print one table row.
    for name, guesser in BASELINES.items():
        guesses = guesser(data["past"], data["past_seen"])  # (N, 1, 30, 2)
        scores = evaluate(guesses, data["future"])          # real future is (N, 30, 2)
        # :.2f = 2 decimals; :.1% = as a percentage with 1 decimal.
        print(f"| {name} | {scores['minADE']:.2f} | {scores['minFDE']:.2f} | {scores['MR']:.1%} |")


if __name__ == "__main__":
    main()
