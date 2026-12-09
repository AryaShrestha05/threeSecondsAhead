"""Build a web page that shows what each guesser predicts, as animated arrows.

Runs the real Python guessers (three_seconds_ahead.baselines) on example cars
and writes a page in demo/out/, which you open in a browser.

HOW IT WORKS
    1. Get some cars: made-up practice scenes (simulate), or real Waymo examples.
    2. Run every guesser on each car, and score it (example_record).
    3. Pack everything as JSON and paste it into demo/template.html (write_page).
       The page's JavaScript only draws; all the maths happens here in Python.

    uv run python scripts/make_demo.py                       # made-up practice scenes
    uv run python scripts/make_demo.py --examples PATH.npz   # real Waymo examples
    uv run python scripts/make_demo.py --open                # also open the page

Scores in the page come from three_seconds_ahead/metrics.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from three_seconds_ahead.baselines import BASELINES
from three_seconds_ahead.data.examples import FUTURE_STEPS, PAST_STEPS, STEP_SECONDS, load_examples, to_car_view
from three_seconds_ahead.metrics import min_ade, min_fde

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "demo" / "template.html"
OUT_DIR = ROOT / "demo" / "out"
SUBSTEPS = 20  # the simulation takes 20 small steps per 0.1 s, so curves come out smooth


# ---------------------------------------------------------------- practice scenes


@dataclass  # a simple container for the values below
class PracticeScene:
    title: str
    note: str  # what to look for
    speed: Callable[[float], float]  # m/s at time t (t = 0 is "now", history is t in [-1, 0])
    turn_rate: Callable[[float], float]  # rad/s at time t, positive = turning left
    noise_m: float = 0.0  # tracking noise added to positions (phone video is noisy)


# Each scene needs two rules: "how fast at time t?" and "how fast turning at time t?".
# Every rule below is a small function: give it a time t (in seconds, 0 = now), get a number back.


def no_turn(t: float) -> float:
    """Drive straight: turning 0 radians per second, always."""
    return 0.0


def speed_15(t: float) -> float:
    """15 m/s (about 54 km/h), always."""
    return 15.0


def speed_10(t: float) -> float:
    """10 m/s (about 36 km/h), always."""
    return 10.0


def speed_7(t: float) -> float:
    """7 m/s (about 25 km/h), always. Roundabout speed."""
    return 7.0


def speed_6(t: float) -> float:
    """6 m/s (about 22 km/h), always. Junction speed."""
    return 6.0


def steady_left_turn(t: float) -> float:
    """Turning left at 0.35 radians (about 20 degrees) per second, the whole time."""
    return 0.35


def right_turn_soon(t: float) -> float:
    """Straight until 0.3 s from now, then turn right (negative = right)."""
    if t > 0.3:
        return -0.55
    return 0.0


def braking_speed(t: float) -> float:
    """14 m/s, braking from 0.3 s ago, losing 4 m/s every second, until stopped."""
    braking_for = max(t + 0.3, 0.0)  # seconds since braking began; 0 before it starts
    speed = 14.0 - 4.0 * braking_for
    return max(speed, 0.0)  # stop at 0 instead of going backwards


def speeding_up(t: float) -> float:
    """1 m/s one second ago, gaining 2.5 m/s every second."""
    seconds_since_start = t + 1.0  # the scene starts at t = -1
    return 1.0 + 2.5 * seconds_since_start


def lane_change_turn(t: float) -> float:
    """Steer left, then back right, so the car ends up one lane over (about 3.5 m), facing
    straight again. Starts 0.5 s ago and takes 3 s. A sine wave gives the smooth left-then-right."""
    start, length, peak = -0.5, 3.0, 0.163
    progress = t - start  # seconds since the lane change began
    if progress < 0 or progress > length:
        return 0.0  # before or after the lane change: drive straight
    return peak * np.sin(2 * np.pi * progress / length)


PRACTICE_SCENES = [
    PracticeScene(
        "Cruising straight",
        "The easy case: the car keeps doing what it's doing, so both guessers are almost perfect.",
        speed=speed_15, turn_rate=no_turn,
    ),
    PracticeScene(
        "Already turning left",
        "The car is mid-turn (think roundabout). 'Keep going straight' flies off the road; "
        "'keep turning' follows the curve because it noticed the heading changing.",
        speed=speed_7, turn_rate=steady_left_turn,
    ),
    PracticeScene(
        "Turn that hasn't started yet",
        "The car drives straight, then turns right 0.3 s from now. Nothing in the past second "
        "hints at it, so BOTH guessers miss. Only a smarter model (e.g. one that knows where "
        "junctions are) could see this coming.",
        speed=speed_6, turn_rate=right_turn_soon,
    ),
    PracticeScene(
        "Braking for a red light",
        "The car is slowing down, but both guessers assume speed stays the same, so they "
        "overshoot: they put the car much further ahead than it really goes.",
        speed=braking_speed, turn_rate=no_turn,
    ),
    PracticeScene(
        "Pulling away from a stop",
        "The opposite of braking: the car is speeding up, so both guessers fall short.",
        speed=speeding_up, turn_rate=no_turn,
    ),
    PracticeScene(
        "Lane change (a cut-in!)",
        "The car is drifting left into the next lane. This is exactly what the final app warns "
        "about. 'Keep turning' over-commits and curls too far; 'keep going straight' "
        "under-commits. Neither knows a lane change ends by straightening out.",
        speed=speed_15, turn_rate=lane_change_turn,
    ),
    PracticeScene(
        "Shaky tracking (like phone video)",
        "Same as 'cruising straight', but each position is off by up to ~25 cm, like positions "
        "measured from a phone video. The guessers only look at the last two points, so a "
        "little wobble becomes a big wrong arrow. That's why the real model reads the whole second.",
        speed=speed_10, turn_rate=no_turn, noise_m=0.25,
    ),
]


def simulate(scene: PracticeScene, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Drive a made-up car from 1 s ago to 3 s from now, following the scene's speed and turn rules.

    Returns past (11, 5) and future (30, 2), from the car's own point of view at "now",
    exactly like the real Waymo examples.
    """
    num_moments = PAST_STEPS + FUTURE_STEPS  # 41 moments, 0.1 s apart
    xy = np.zeros((num_moments, 2))  # (41, 2) positions on a made-up map
    heading = np.zeros(num_moments)  # (41,)
    velocity = np.zeros((num_moments, 2))  # (41, 2)

    position = np.zeros(2)  # the car starts at (0, 0) on the map...
    direction = 0.0  # ...facing +x
    small_step = STEP_SECONDS / SUBSTEPS  # seconds per small step

    for moment in range(num_moments):
        time = (moment - (PAST_STEPS - 1)) * STEP_SECONDS  # -1.0, -0.9, ..., 0.0 (now), ..., 3.0

        # Drive from the previous moment to this one in small steps:
        # move a little in the direction we face, then turn a little.
        if moment > 0:
            for step in range(SUBSTEPS):
                step_time = time - STEP_SECONDS + step * small_step
                speed = scene.speed(step_time)
                facing = np.array([np.cos(direction), np.sin(direction)])  # unit arrow we face along
                position = position + speed * small_step * facing
                direction = direction + scene.turn_rate(step_time) * small_step

        xy[moment] = position
        heading[moment] = direction
        facing = np.array([np.cos(direction), np.sin(direction)])
        velocity[moment] = scene.speed(time) * facing

    # Shaky tracking: add random wobble, like positions measured from phone video.
    if scene.noise_m:
        xy = xy + rng.normal(0, scene.noise_m / 2, xy.shape)
        heading = heading + rng.normal(0, 0.05, heading.shape)

    # Redraw from the car's point of view at "now", like examples.py does for Waymo cars.
    now = PAST_STEPS - 1
    seen = np.ones(num_moments, dtype=bool)
    car_view = to_car_view(xy, velocity, heading, seen, origin=xy[now], car_heading=float(heading[now]))  # (41, 5)
    past = car_view[:PAST_STEPS]  # (11, 5)
    future = car_view[PAST_STEPS:, :2]  # (30, 2)
    return past, future


# ---------------------------------------------------------------- shared


def scores_for(guesses: np.ndarray, future: np.ndarray) -> dict:
    """guesses (1, K, T, 2), future (T, 2) -> one example's scores."""
    return {"ade": min_ade(guesses, future[None]), "fde": min_fde(guesses, future[None])}


def example_record(title: str, note: str, past: np.ndarray, past_seen: np.ndarray, future: np.ndarray,
                   neighbors: list[list[list[float]]] | None = None) -> dict:
    """Run every guesser on one car and package everything the page draws.

    past (11, 5), past_seen (11,), future (30, 2).
    """
    paths, scores = {}, {}
    for name, guesser in BASELINES.items():
        guesses = guesser(past[None], past_seen[None])  # (1, 1, 30, 2)
        paths[name] = guesses[0, 0].round(3).tolist()
        scores[name] = scores_for(guesses, future)
    return {
        "title": title,
        "note": note,
        "past": past[:, :2].round(3).tolist(),
        "past_valid": past_seen.tolist(),
        "future": future.round(3).tolist(),
        "guesses": paths,
        "scores": scores,
        "neighbors": neighbors or [],
    }


def practice_examples(seed: int) -> list[dict]:
    """Every practice scene, simulated, run through the guessers."""
    rng = np.random.default_rng(seed)  # random numbers for the wobble; same seed = same wobble
    records = []
    for scene in PRACTICE_SCENES:
        past, future = simulate(scene, rng)
        always_seen = np.ones(PAST_STEPS, dtype=bool)
        records.append(example_record(scene.title, scene.note, past, always_seen, future))
    return records


def waymo_examples(paths: list[Path], count: int, seed: int) -> list[dict]:
    """`count` random real cars from the example files, run through the guessers."""
    examples = load_examples(paths)
    num_cars = len(examples["past"])
    rng = np.random.default_rng(seed)
    picked = rng.choice(num_cars, size=min(count, num_cars), replace=False)  # random cars, no repeats

    records = []
    for car in sorted(picked):
        # Each neighbour's trail: its x, y at the moments it was seen.
        trails = []
        for neighbour in range(examples["neighbour_past"].shape[1]):
            seen = examples["neighbour_past_seen"][car, neighbour]  # (11,)
            if seen.any():
                xy = examples["neighbour_past"][car, neighbour, :, :2]  # (11, 2)
                trails.append(xy[seen].round(3).tolist())

        title = f"Waymo car {examples['track_id'][car]} · scene {str(examples['scenario_id'][car])[:8]}"
        note = "A real car from the Waymo data. Grey trails are nearby road users."
        records.append(example_record(
            title, note, examples["past"][car], examples["past_seen"][car], examples["future"][car], trails
        ))
    return records


def write_page(examples: list[dict], source: str, out: Path) -> None:
    """Paste the data into the page template and save it."""
    data = {"source": source, "dt": STEP_SECONDS, "guessers": list(BASELINES), "examples": examples}
    payload = json.dumps(data).replace("</", "<\\/")  # never let data close the <script> tag
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)


def main() -> None:
    # Command-line options, e.g. --examples file.npz --open
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, nargs="+", help="example file(s) (.npz); default: practice scenes")
    parser.add_argument("--count", type=int, default=25, help="how many Waymo examples to show")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="where to write the page (default: demo/out/...)")
    parser.add_argument("--open", action="store_true", help="open the page in your browser")
    args = parser.parse_args()

    if args.examples:
        examples, source = waymo_examples(args.examples, args.count, args.seed), "Waymo examples"
        out = args.out or OUT_DIR / "waymo_demo.html"
    else:
        examples, source = practice_examples(args.seed), "Practice scenes (made up)"
        out = args.out or OUT_DIR / "practice_demo.html"
    write_page(examples, source, out)
    print(f"Wrote {len(examples)} examples to {out}")
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
