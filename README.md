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

## Optional arguments

```bash
uv run python main.py --camera 0 --max-hands 2
uv run hand-detect --camera 1 --model models/hand_landmarker.task
```

Press `Q` or `ESC` to quit the window.
