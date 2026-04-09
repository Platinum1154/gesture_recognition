# MediaPipe Hand Detection

This example uses `uv` to manage dependencies and runs hand detection with a webcam.

## Install dependencies

```bash
uv sync
```

## Run

```bash
uv run python main.py
```

Or:

```bash
uv run hand-detect
```

On the first run, the program automatically downloads the official MediaPipe
hand landmarker model to `models/hand_landmarker.task`.

## Gesture example

```bash
uv run hand-gesture
```

Or:

```bash
uv run python gesture_example.py
```

This example estimates finger states from hand landmarks and shows:

- `count=0..5`
- gesture names such as `fist`, `point`, `victory`, `open_palm`, `thumbs_up`
- the raw finger pattern as `thumb index middle ring pinky`

## Optional arguments

```bash
uv run python main.py --camera 0 --max-hands 2
uv run hand-detect --camera 1 --model models/hand_landmarker.task
uv run hand-gesture --camera 1 --max-hands 2
```

Press `Q` or `ESC` to quit the window.
