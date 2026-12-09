"""Step 3 of the data path: cut scenes into examples, one car each, from that car's point of view.

WHERE THIS FITS
    waymo_files.py  ->  waymo_scenes.py  ->  examples.py  ->  batches.py
                                             (you are here)

WHAT AN EXAMPLE IS
    One car at one "now": its last second, where it really went next, and who was nearby.
    Everything is redrawn from the car's own point of view: the car sits at (0, 0) at "now",
    facing +x (forward). +y is to its left. That way "driving forward" always means
    "x goes up", whichever way the car faced on Waymo's map.

    Each moment has 5 numbers: [x, y, vx, vy, heading].

WHAT AN EXAMPLE FILE (.npz) HOLDS    (N = number of examples)
    past                 (N, 11, 5)      the car's last second; index 10 is "now"
    past_seen            (N, 11)         False where the car wasn't seen (that row is zeros)
    future               (N, 30, 2)      where it really went: x, y for 0.1 .. 3.0 s
    neighbour_past       (N, 16, 11, 5)  nearby road users' last second, nearest first
    neighbour_past_seen  (N, 16, 11)     all False for empty neighbour slots
    neighbour_type       (N, 16)         Waymo's road-user code, 0 for empty slots
    origin_world         (N, 2)          where the car was on Waymo's map at "now"
    heading_world        (N,)            which way it faced on Waymo's map
    track_id             (N,)            Waymo's id for the car
    scenario_id          (N,)            Waymo's id for the scene

READ IN THIS ORDER
    scene_from_waymo  ->  examples_from_scene  ->  convert_waymo_file  ->  load_examples
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .waymo_files import read_tfrecord
from .waymo_scenes import TYPE_VEHICLE, parse_scenario

STEP_SECONDS = 0.1  # Waymo records 10 times a second
PAST_STEPS = 11  # 1 s of past plus "now"
FUTURE_STEPS = 30  # 3 s ahead
MAX_NEIGHBOURS = 16
NEIGHBOUR_RADIUS_METRES = 30.0
NUMBERS_PER_MOMENT = 5  # x, y, vx, vy, heading

EXAMPLE_KEYS = (
    "past", "past_seen", "future",
    "neighbour_past", "neighbour_past_seen", "neighbour_type",
    "origin_world", "heading_world", "track_id", "scenario_id",
)


def wrap_angle(angle):
    """Bring an angle into -pi..pi, the short way round. E.g. 270 degrees left = 90 degrees right."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- one scene as arrays


@dataclass  # a dataclass is a simple container: it just holds the named values below
class Scene:
    """One Waymo scene as numpy arrays, everything on Waymo's map.

    A = number of road users in the scene, T = number of moments (91, i.e. 9 s).
    """

    scenario_id: str
    now_index: int  # which moment is "now" (10)
    xy_world: np.ndarray  # (A, T, 2) positions
    velocity_world: np.ndarray  # (A, T, 2)
    heading_world: np.ndarray  # (A, T)
    seen: np.ndarray  # (A, T) True / False
    object_type: np.ndarray  # (A,) TYPE_VEHICLE etc.
    track_id: np.ndarray  # (A,)
    chosen_by_waymo: list[int]  # road users Waymo marks as worth predicting


def scene_from_waymo(scenario) -> Scene:
    """Copy a parsed Waymo scene (from waymo_scenes.py) into numpy arrays."""
    num_road_users = len(scenario.tracks)
    num_moments = len(scenario.timestamps_seconds)

    # Empty arrays, filled in below.
    xy = np.zeros((num_road_users, num_moments, 2))
    velocity = np.zeros((num_road_users, num_moments, 2))
    heading = np.zeros((num_road_users, num_moments))
    seen = np.zeros((num_road_users, num_moments), dtype=bool)

    # enumerate() gives each item together with its position: 0, 1, 2, ...
    for user, track in enumerate(scenario.tracks):
        for moment, state in enumerate(track.states[:num_moments]):
            xy[user, moment] = (state.center_x, state.center_y)
            velocity[user, moment] = (state.velocity_x, state.velocity_y)
            heading[user, moment] = state.heading
            seen[user, moment] = state.valid

    object_types = [track.object_type for track in scenario.tracks]  # one per road user
    track_ids = [track.id for track in scenario.tracks]
    chosen = [choice.track_index for choice in scenario.tracks_to_predict]

    return Scene(
        scenario_id=scenario.scenario_id,
        now_index=scenario.current_time_index,
        xy_world=xy,
        velocity_world=velocity,
        heading_world=heading,
        seen=seen,
        object_type=np.array(object_types, dtype=np.int8),
        track_id=np.array(track_ids, dtype=np.int32),
        chosen_by_waymo=chosen,
    )


# ---------------------------------------------------------------- the car's point of view


def to_car_view(xy, velocity, heading, seen, origin, car_heading) -> np.ndarray:
    """Move and rotate positions from Waymo's map into the car's own point of view.

    xy (..., 2), velocity (..., 2), heading (...), seen (...)  ->  (..., 5) [x, y, vx, vy, heading]
    origin: where the car is on the map; car_heading: which way it faces (radians).
    Moments that weren't seen come out as all zeros.
    """
    # A rotation that turns the map so the car faces +x.
    cos, sin = np.cos(car_heading), np.sin(car_heading)
    world_to_car = np.array([[cos, sin], [-sin, cos]])  # (2, 2)

    # Positions: shift so the car is at (0, 0), then rotate.
    # `@` is matrix multiplication: it applies the rotation to every (x, y) at once.
    xy_car = (xy - origin) @ world_to_car.T
    # Velocities only rotate: a direction doesn't depend on where you stand.
    velocity_car = velocity @ world_to_car.T
    # Headings: subtract the car's own heading, so the car itself faces 0.
    heading_car = wrap_angle(heading - car_heading)

    # Glue the 5 numbers together along the last axis: [x, y, vx, vy, heading].
    numbers = np.concatenate([xy_car, velocity_car, heading_car[..., None]], axis=-1)

    # np.where(condition, a, b) = "a where the condition is True, b where it's False".
    # Here: keep the numbers where seen, put 0 where not seen.
    return np.where(seen[..., None], numbers, 0.0)


def users_in_car_view(scene: Scene, users, moments: slice, seen, origin, car_heading) -> np.ndarray:
    """Some road users at some moments, from one car's point of view. Just a shortcut for to_car_view."""
    return to_car_view(
        scene.xy_world[users, moments],
        scene.velocity_world[users, moments],
        scene.heading_world[users, moments],
        seen,
        origin,
        car_heading,
    )


# ---------------------------------------------------------------- scene -> examples


def cars_to_use(scene: Scene, which: str) -> list[int]:
    """'chosen': only the cars Waymo picked (used for the test set). 'all': every road user (training)."""
    if which == "chosen":
        return list(scene.chosen_by_waymo)
    if which == "all":
        return list(range(len(scene.track_id)))
    raise ValueError(f"unknown choice {which!r}")


def nearest_neighbours(scene: Scene, car: int, origin: np.ndarray) -> np.ndarray:
    """Up to MAX_NEIGHBOURS road users seen now, within NEIGHBOUR_RADIUS_METRES, nearest first."""
    now = scene.now_index
    everyone = np.arange(len(scene.seen))  # 0, 1, ..., A-1

    # Everyone seen now, except the car itself. flatnonzero gives the positions of the Trues.
    others = np.flatnonzero(scene.seen[:, now] & (everyone != car))

    # How far each of them is from the car, in metres.
    distance = np.linalg.norm(scene.xy_world[others, now] - origin, axis=-1)

    # Keep the close ones, sort them nearest first (argsort gives the order), keep at most 16.
    close = distance <= NEIGHBOUR_RADIUS_METRES
    close_others = others[close]
    nearest_first = np.argsort(distance[close], kind="stable")
    return close_others[nearest_first][:MAX_NEIGHBOURS]


def examples_from_scene(scene: Scene, which: str = "chosen") -> list[dict]:
    """One example per usable car: a vehicle, seen now, and seen at all 30 future moments.

    Requiring the whole future means scoring never has to deal with gaps.
    """
    now = scene.now_index
    num_moments = scene.xy_world.shape[1]

    # The scene must have a full second before "now" and 3 full seconds after it.
    has_full_past = now - (PAST_STEPS - 1) >= 0
    has_full_future = now + FUTURE_STEPS < num_moments
    if not (has_full_past and has_full_future):
        return []

    # slice(a, b) means "moments a up to (not including) b", like list[a:b].
    past_moments = slice(now - PAST_STEPS + 1, now + 1)  # 11 moments ending at now
    future_moments = slice(now + 1, now + 1 + FUTURE_STEPS)  # the 30 moments after now

    examples = []
    for car in cars_to_use(scene, which):
        # Skip anything that isn't a vehicle we can follow for the whole 3 s.
        is_vehicle = scene.object_type[car] == TYPE_VEHICLE
        seen_now = scene.seen[car, now]
        seen_whole_future = scene.seen[car, future_moments].all()
        if not (is_vehicle and seen_now and seen_whole_future):
            continue

        # The car's position and heading on the map at "now": the centre of its point of view.
        origin = scene.xy_world[car, now]  # (2,)
        car_heading = float(scene.heading_world[car, now])

        # The car itself: last second, and the real next 3 s (x and y only).
        past_seen = scene.seen[car, past_moments].copy()  # (11,)
        past = users_in_car_view(scene, car, past_moments, past_seen, origin, car_heading)  # (11, 5)
        future_seen = scene.seen[car, future_moments]
        future = users_in_car_view(scene, car, future_moments, future_seen, origin, car_heading)  # (30, 5)
        future = future[:, :2]  # (30, 2) keep x, y

        # Neighbours, in fixed-size arrays. Slots beyond the real neighbours stay empty (zeros / False).
        neighbours = nearest_neighbours(scene, car, origin)
        count = len(neighbours)
        neighbour_past = np.zeros((MAX_NEIGHBOURS, PAST_STEPS, NUMBERS_PER_MOMENT))
        neighbour_past_seen = np.zeros((MAX_NEIGHBOURS, PAST_STEPS), dtype=bool)
        neighbour_type = np.zeros(MAX_NEIGHBOURS, dtype=np.int8)
        if count > 0:
            neighbour_past_seen[:count] = scene.seen[neighbours, past_moments]
            neighbour_past[:count] = users_in_car_view(
                scene, neighbours, past_moments, neighbour_past_seen[:count], origin, car_heading
            )
            neighbour_type[:count] = scene.object_type[neighbours]

        examples.append({
            "past": past.astype(np.float32),
            "past_seen": past_seen,
            "future": future.astype(np.float32),
            "neighbour_past": neighbour_past.astype(np.float32),
            "neighbour_past_seen": neighbour_past_seen,
            "neighbour_type": neighbour_type,
            "origin_world": origin.astype(np.float64),
            "heading_world": np.float64(car_heading),
            "track_id": np.int32(scene.track_id[car]),
            "scenario_id": scene.scenario_id,
        })
    return examples


# ---------------------------------------------------------------- saving and loading


def empty_examples() -> dict[str, np.ndarray]:
    """Zero examples, with the right shapes, for a file that had no usable cars."""
    return {
        "past": np.zeros((0, PAST_STEPS, NUMBERS_PER_MOMENT), np.float32),
        "past_seen": np.zeros((0, PAST_STEPS), bool),
        "future": np.zeros((0, FUTURE_STEPS, 2), np.float32),
        "neighbour_past": np.zeros((0, MAX_NEIGHBOURS, PAST_STEPS, NUMBERS_PER_MOMENT), np.float32),
        "neighbour_past_seen": np.zeros((0, MAX_NEIGHBOURS, PAST_STEPS), bool),
        "neighbour_type": np.zeros((0, MAX_NEIGHBOURS), np.int8),
        "origin_world": np.zeros((0, 2)),
        "heading_world": np.zeros((0,)),
        "track_id": np.zeros((0,), np.int32),
        "scenario_id": np.zeros((0,), dtype="<U1"),
    }


def stack_examples(examples: list[dict]) -> dict[str, np.ndarray]:
    """A list of single examples  ->  one array per key, with N (the number of examples) in front."""
    if not examples:
        return empty_examples()
    stacked = {}
    for key in EXAMPLE_KEYS:
        values = [example[key] for example in examples]  # this key, from every example
        stacked[key] = np.array(values) if key == "scenario_id" else np.stack(values)
    return stacked


def convert_waymo_file(waymo_file: str | Path, example_file: str | Path, which: str = "chosen") -> int:
    """Waymo file (.tfrecord)  ->  example file (.npz). Returns how many examples were written."""
    examples = []
    for scene_bytes in read_tfrecord(waymo_file):
        scene = scene_from_waymo(parse_scenario(scene_bytes))
        examples.extend(examples_from_scene(scene, which))  # extend = add every item of a list

    example_file = Path(example_file)
    example_file.parent.mkdir(parents=True, exist_ok=True)  # make the folder if it's missing
    # ** unpacks the dictionary: every key becomes a named array in the .npz file.
    np.savez_compressed(example_file, **stack_examples(examples))
    return len(examples)


def load_examples(example_files) -> dict[str, np.ndarray]:
    """Load one or more example files and join them into one set of arrays."""
    if not example_files:
        raise ValueError("no example files given")

    files = []
    for path in example_files:
        with np.load(path, allow_pickle=False) as file:
            files.append({key: file[key] for key in EXAMPLE_KEYS})  # copy every array out

    joined = {}
    for key in EXAMPLE_KEYS:
        joined[key] = np.concatenate([file[key] for file in files])  # stack the files end to end
    return joined
