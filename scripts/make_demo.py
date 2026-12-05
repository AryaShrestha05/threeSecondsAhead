"""Build a web page that shows what each guesser predicts, as animated arrows.

Runs the real Python guessers (three_seconds_ahead.baselines) on example cars
and writes a page in demo/out/, which you open in a browser.

    uv run python scripts/make_demo.py                       # made-up practice scenes
    uv run python scripts/make_demo.py --shard PATH.npz      # real Waymo examples
    uv run python scripts/make_demo.py --open                # also open the page

Scores in the page come from YOUR metrics code (three_seconds_ahead/metrics).
Until that's filled in, the page shows the arrows without scores.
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
from three_seconds_ahead.data.make_examples import DT, FUT_LEN, HIST_LEN, load_shards, to_target_frame
from three_seconds_ahead.metrics import min_ade, min_fde

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "demo" / "template.html"
OUT_DIR = ROOT / "demo" / "out"
SUBSTEPS = 20  # finer simulation steps between 0.1 s samples, so curves are smooth


# ---------------------------------------------------------------- practice scenes


@dataclass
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
    """Drive the scene from t = -1 s to t = +3 s.

    Returns:
        hist (11, 5) and fut (30, 2), in the car's own point of view at "now"
        (car at origin, facing +x), exactly like the converted Waymo examples.
    """
    num_steps = HIST_LEN + FUT_LEN  # 41 samples, 0.1 s apart
    xy = np.zeros((num_steps, 2))  # (T, 2) world frame
    heading = np.zeros(num_steps)  # (T,)
    vel = np.zeros((num_steps, 2))  # (T, 2)
    pos, yaw = np.zeros(2), 0.0
    h = DT / SUBSTEPS
    for i in range(num_steps):
        t = (i - (HIST_LEN - 1)) * DT
        if i > 0:
            for j in range(SUBSTEPS):
                tj = t - DT + j * h
                v = scene.speed(tj)
                pos = pos + v * h * np.array([np.cos(yaw), np.sin(yaw)])
                yaw += scene.turn_rate(tj) * h
        xy[i], heading[i] = pos, yaw
        vel[i] = scene.speed(t) * np.array([np.cos(yaw), np.sin(yaw)])

    if scene.noise_m:
        xy = xy + rng.normal(0, scene.noise_m / 2, xy.shape)
        heading = heading + rng.normal(0, 0.05, heading.shape)

    now = HIST_LEN - 1
    valid = np.ones(num_steps, dtype=bool)
    local = to_target_frame(xy, vel, heading, valid, origin=xy[now], yaw=float(heading[now]))  # (41, 5)
    return local[:HIST_LEN], local[HIST_LEN:, :2]


# ---------------------------------------------------------------- shared


def scores_for(pred: np.ndarray, fut: np.ndarray) -> dict | None:
    """One example's scores from the user's metrics, or None if not written yet.

    pred (1, K, T, 2), fut (T, 2).
    """
    try:
        return {"ade": min_ade(pred, fut[None]), "fde": min_fde(pred, fut[None])}
    except NotImplementedError:
        return None


def example_record(title: str, note: str, hist: np.ndarray, hist_valid: np.ndarray, fut: np.ndarray,
                   neighbors: list[list[list[float]]] | None = None) -> dict:
    """Run every guesser on one car and package everything the page draws.

    hist (11, 5), hist_valid (11,), fut (30, 2).
    """
    guesses, scores = {}, {}
    for name, guesser in BASELINES.items():
        pred = guesser(hist[None], hist_valid[None])  # (1, 1, 30, 2)
        guesses[name] = pred[0, 0].round(3).tolist()
        scores[name] = scores_for(pred, fut)
    return {
        "title": title,
        "note": note,
        "past": hist[:, :2].round(3).tolist(),
        "past_valid": hist_valid.tolist(),
        "future": fut.round(3).tolist(),
        "guesses": guesses,
        "scores": scores,
        "neighbors": neighbors or [],
    }


def practice_examples(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for scene in PRACTICE_SCENES:
        hist, fut = simulate(scene, rng)
        out.append(example_record(scene.title, scene.note, hist, np.ones(HIST_LEN, dtype=bool), fut))
    return out


def shard_examples(paths: list[Path], count: int, seed: int) -> list[dict]:
    shard = load_shards(paths)
    n = len(shard["hist"])
    rng = np.random.default_rng(seed)
    picks = rng.choice(n, size=min(count, n), replace=False)
    out = []
    for i in sorted(picks):
        nbrs = []
        for hist_xy, valid in zip(shard["nbr_hist"][i, :, :, :2], shard["nbr_valid"][i]):  # (11, 2), (11,)
            if valid.any():
                nbrs.append(hist_xy[valid].round(3).tolist())
        title = f"Waymo car {shard['track_id'][i]} · scene {str(shard['scenario_id'][i])[:8]}"
        out.append(example_record(title, "A real car from the Waymo data. Grey trails are nearby road users.",
                                  shard["hist"][i], shard["hist_valid"][i], shard["fut"][i], nbrs))
    return out


def write_page(examples: list[dict], source: str, out: Path) -> None:
    data = {"source": source, "dt": DT, "guessers": list(BASELINES), "examples": examples}
    payload = json.dumps(data).replace("</", "<\\/")  # never let data close the <script> tag
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard", type=Path, nargs="+", help="converted .npz shard(s); default: practice scenes")
    p.add_argument("--count", type=int, default=25, help="how many Waymo examples to show")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="where to write the page (default: demo/out/...)")
    p.add_argument("--open", action="store_true", help="open the page in your browser")
    args = p.parse_args()

    if args.shard:
        examples, source = shard_examples(args.shard, args.count, args.seed), "Waymo examples"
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
