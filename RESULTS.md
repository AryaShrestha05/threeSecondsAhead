# Results

3-second trajectory prediction, 1 s of history at 10 Hz. Lower is better.
Reproduce with `uv run python scripts/evaluate_baselines.py`.

**Eval set:** Waymo Open Motion Dataset, validation file `00000`: 1,039 vehicles from 282 scenes
(Waymo's `tracks_to_predict`, vehicles valid for the full 3 s future).

| Model | minADE@1 (m) | minFDE@1 (m) | MR@1, 2 m |
|---|---|---|---|
| Constant velocity | 1.97 | 5.36 | 77.2% |
| Constant turn rate (CTRV) | 1.76 | 4.87 | 76.9% |
| Transformer, K=6 | TBD | TBD | TBD |

Notes:
- The baselines use only past positions and headings (no Waymo velocity field), so they would run
  unchanged on tracks from dashcam video. Speed comes from the last two valid frames.
- Miss rate uses a flat 2 m threshold at t = 3 s (Argoverse style), not Waymo's speed-scaled one.
