"""Convert WOMD scenarios into target-centric samples and .npz shards.

Every sample is centered on one target vehicle at the scenario's current time:
the origin is the target's position and +x points along its heading.

Per-agent features, shape (..., HIST_LEN, 5): [x, y, vx, vy, heading], all in
the target frame. Invalid timesteps are zeroed and flagged False in the mask.

Shard arrays (N = number of samples):
    hist         (N, 11, 5)      float32  target history; index 10 is "now"
    hist_valid   (N, 11)         bool
    fut          (N, 30, 2)      float32  target future xy, t = 0.1 .. 3.0 s
    nbr_hist     (N, 16, 11, 5)  float32  neighbours, nearest first
    nbr_valid    (N, 16, 11)     bool     all False for padding rows
    nbr_type     (N, 16)         int8     WOMD object type, 0 for padding
    origin       (N, 2)          float64  target position, world frame
    yaw          (N,)            float64  target heading, world frame
    track_id     (N,)            int32
    scenario_id  (N,)            str
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .waymo_scene_format import TYPE_VEHICLE, parse_scenario
from .waymo_file_reader import read_tfrecord

DT = 0.1
HIST_LEN = 11  # 1.0 s of history at 10 Hz, plus the current frame
FUT_LEN = 30  # 3.0 s at 10 Hz
MAX_NEIGHBORS = 16
NEIGHBOR_RADIUS = 30.0  # metres
NUM_FEATURES = 5

SHARD_KEYS = (
    "hist", "hist_valid", "fut", "nbr_hist", "nbr_valid", "nbr_type",
    "origin", "yaw", "track_id", "scenario_id",
)


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class ScenarioArrays:
    scenario_id: str
    current_index: int
    xy: np.ndarray  # (A, T, 2) float64
    vel: np.ndarray  # (A, T, 2)
    heading: np.ndarray  # (A, T)
    valid: np.ndarray  # (A, T) bool
    object_type: np.ndarray  # (A,)
    track_id: np.ndarray  # (A,)
    tracks_to_predict: list[int]


def scenario_to_arrays(scenario) -> ScenarioArrays:
    num_steps = len(scenario.timestamps_seconds) or max((len(t.states) for t in scenario.tracks), default=0)
    num_agents = len(scenario.tracks)
    xy = np.zeros((num_agents, num_steps, 2))
    vel = np.zeros((num_agents, num_steps, 2))
    heading = np.zeros((num_agents, num_steps))
    valid = np.zeros((num_agents, num_steps), dtype=bool)
    for a, track in enumerate(scenario.tracks):
        for t, s in enumerate(track.states[:num_steps]):
            xy[a, t] = (s.center_x, s.center_y)
            vel[a, t] = (s.velocity_x, s.velocity_y)
            heading[a, t] = s.heading
            valid[a, t] = s.valid
    return ScenarioArrays(
        scenario_id=scenario.scenario_id,
        current_index=scenario.current_time_index,
        xy=xy,
        vel=vel,
        heading=heading,
        valid=valid,
        object_type=np.array([t.object_type for t in scenario.tracks], dtype=np.int8),
        track_id=np.array([t.id for t in scenario.tracks], dtype=np.int32),
        tracks_to_predict=[p.track_index for p in scenario.tracks_to_predict],
    )


def to_target_frame(xy, vel, heading, valid, origin, yaw) -> np.ndarray:
    """Rotate/translate world-frame states into the target frame -> (..., 5) features."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])  # world -> local
    local_xy = (xy - origin) @ rot.T
    local_vel = vel @ rot.T
    local_heading = wrap_angle(heading - yaw)
    feats = np.concatenate([local_xy, local_vel, local_heading[..., None]], axis=-1)
    return np.where(valid[..., None], feats, 0.0)


def candidate_targets(arr: ScenarioArrays, mode: str) -> list[int]:
    if mode == "predict":
        return list(arr.tracks_to_predict)
    if mode == "all":
        return list(range(len(arr.track_id)))
    raise ValueError(f"unknown target mode {mode!r}")


def extract_samples(arr: ScenarioArrays, targets: str = "predict") -> list[dict]:
    """Build one sample per eligible target vehicle.

    A target is eligible if it is a vehicle, valid now, and valid at every one
    of the 30 future steps (so metrics never need a future mask).
    """
    c = arr.current_index
    num_steps = arr.xy.shape[1]
    if c - (HIST_LEN - 1) < 0 or c + FUT_LEN >= num_steps:
        return []
    hist_sl = slice(c - HIST_LEN + 1, c + 1)
    fut_sl = slice(c + 1, c + 1 + FUT_LEN)

    samples = []
    for i in candidate_targets(arr, targets):
        if arr.object_type[i] != TYPE_VEHICLE or not arr.valid[i, c] or not arr.valid[i, fut_sl].all():
            continue
        origin, yaw = arr.xy[i, c], float(arr.heading[i, c])

        hist = to_target_frame(arr.xy[i, hist_sl], arr.vel[i, hist_sl], arr.heading[i, hist_sl],
                               arr.valid[i, hist_sl], origin, yaw)
        fut = to_target_frame(arr.xy[i, fut_sl], arr.vel[i, fut_sl], arr.heading[i, fut_sl],
                              arr.valid[i, fut_sl], origin, yaw)[:, :2]

        others = np.flatnonzero(arr.valid[:, c] & (np.arange(len(arr.valid)) != i))
        dist = np.linalg.norm(arr.xy[others, c] - origin, axis=-1)
        keep = dist <= NEIGHBOR_RADIUS
        nbrs = others[keep][np.argsort(dist[keep], kind="stable")][:MAX_NEIGHBORS]

        nbr_hist = np.zeros((MAX_NEIGHBORS, HIST_LEN, NUM_FEATURES))
        nbr_valid = np.zeros((MAX_NEIGHBORS, HIST_LEN), dtype=bool)
        nbr_type = np.zeros(MAX_NEIGHBORS, dtype=np.int8)
        n = len(nbrs)
        if n:
            nbr_valid[:n] = arr.valid[nbrs, hist_sl]
            nbr_hist[:n] = to_target_frame(arr.xy[nbrs, hist_sl], arr.vel[nbrs, hist_sl],
                                           arr.heading[nbrs, hist_sl], nbr_valid[:n], origin, yaw)
            nbr_type[:n] = arr.object_type[nbrs]

        samples.append({
            "hist": hist.astype(np.float32),
            "hist_valid": arr.valid[i, hist_sl].copy(),
            "fut": fut.astype(np.float32),
            "nbr_hist": nbr_hist.astype(np.float32),
            "nbr_valid": nbr_valid,
            "nbr_type": nbr_type,
            "origin": origin.astype(np.float64),
            "yaw": np.float64(yaw),
            "track_id": np.int32(arr.track_id[i]),
            "scenario_id": arr.scenario_id,
        })
    return samples


def stack_samples(samples: list[dict]) -> dict[str, np.ndarray]:
    if not samples:
        return {
            "hist": np.zeros((0, HIST_LEN, NUM_FEATURES), np.float32),
            "hist_valid": np.zeros((0, HIST_LEN), bool),
            "fut": np.zeros((0, FUT_LEN, 2), np.float32),
            "nbr_hist": np.zeros((0, MAX_NEIGHBORS, HIST_LEN, NUM_FEATURES), np.float32),
            "nbr_valid": np.zeros((0, MAX_NEIGHBORS, HIST_LEN), bool),
            "nbr_type": np.zeros((0, MAX_NEIGHBORS), np.int8),
            "origin": np.zeros((0, 2)),
            "yaw": np.zeros((0,)),
            "track_id": np.zeros((0,), np.int32),
            "scenario_id": np.zeros((0,), dtype="<U1"),
        }
    out = {k: np.stack([s[k] for s in samples]) for k in SHARD_KEYS if k != "scenario_id"}
    out["scenario_id"] = np.array([s["scenario_id"] for s in samples])
    return out


def convert_tfrecord(src: str | Path, dst: str | Path, targets: str = "predict") -> int:
    """Convert one scenario TFRecord file into one .npz shard. Returns #samples."""
    samples = []
    for record in read_tfrecord(src):
        samples.extend(extract_samples(scenario_to_arrays(parse_scenario(record)), targets))
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **stack_samples(samples))
    return len(samples)


def load_shards(paths) -> dict[str, np.ndarray]:
    """Load and concatenate one or more .npz shards."""
    parts = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            parts.append({k: z[k] for k in SHARD_KEYS})
    if not parts:
        raise ValueError("no shards given")
    return {k: np.concatenate([p[k] for p in parts]) for k in SHARD_KEYS}
