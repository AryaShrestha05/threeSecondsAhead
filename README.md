# Three Seconds Ahead

Predict where nearby cars will be over the next 3 seconds from phone dashcam video,
and warn out loud before one cuts into your lane.

> **Status:** building the predictor. Data pipeline, baselines and scoring are done.
> Results so far: [RESULTS.md](RESULTS.md)

## How it works

```mermaid
flowchart LR
    A[Phone video] --> B[Detect]
    B --> C[Track]
    C --> D[Positions in metres]
    E[GPS + sensors] --> F[Own motion]
    D --> G[Predict 3 s ahead]
    F --> G
    G --> H[Spoken warning]

    style G fill:#ffe9b3,stroke:#c98a00,color:#000
```

1. **Detect** cars, bikes and people in each video frame.
2. **Track** each one, so the same car keeps the same ID.
3. **Positions:** turn boxes in the image into positions in metres, seen from above.
4. **Own motion** from the phone's GPS and motion sensors.
5. **Predict** 6 possible paths for each car over the next 3 s. *(in progress)*
6. **Warn** if a likely path cuts into your lane.

The predictor learns from the [Waymo Open Motion Dataset](https://waymo.com/open/data/motion/),
where the real futures are known.

## How the code fits together

```mermaid
flowchart TD
    raw[(Waymo files)] --> files[waymo_files]
    files --> scenes[waymo_scenes]
    scenes --> examples[examples]
    examples --> saved[(Example files)]
    saved --> batches[batches]
    saved --> guessers[simple_guessers]
    batches --> model[predictor]
    guessers --> scores[guess_scores]
    model --> scores
    scores --> results[RESULTS.md]
```

**`three_seconds_ahead/data/`**: Waymo data, step by step
- `waymo_files.py`: reads Waymo's file format, one scene at a time
- `waymo_scenes.py`: unpacks a scene into road users and their positions
- `examples.py`: one car per example, from its own point of view
- `batches.py`: shuffled batches for training

**`three_seconds_ahead/baselines/simple_guessers.py`**: "keep going straight" and "keep turning", the scores to beat

**`three_seconds_ahead/metrics/guess_scores.py`**: how far off a guess is (minADE, minFDE, miss rate)

**`three_seconds_ahead/model/predictor.py`**: the transformer

**`scripts/`**: convert data, print the results table, build the demo page

**`tests/`**: one test file per code file, with the same name

**`notebooks/`**: walkthroughs of the data and the scoring

## Key names

Each example is seen from the car's own point of view: it is at (0, 0) "now", facing forward (+x).

- `past`: the car's last second, 11 moments (N, 11, 5)
- `past_seen`: which of those moments the car was actually seen (N, 11)
- `future`: where it really went over the next 3 s (N, 30, 2)
- `guesses`: K guessed paths per car (N, K, 30, 2)

Units are metres, seconds and radians.

## Run it

```bash
uv sync                                       # install
uv run pytest                                 # tests
uv run python scripts/convert_waymo.py        # Waymo files -> example files
uv run python scripts/evaluate_baselines.py   # results table
uv run python scripts/make_demo.py --open     # demo page
```

Waymo data is not included. Download the Motion Dataset (`scenario` format) from
[waymo.com/open](https://waymo.com/open/) into `data/waymo/raw/`.
It is licensed for non-commercial use only.
