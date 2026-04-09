import argparse
import shutil
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models") / "hand_landmarker.task"
WINDOW_TITLE = "MediaPipe Hand Detection"


def download_model(model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_suffix(model_path.suffix + ".tmp")

    with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
        with temp_path.open("wb") as file:
            shutil.copyfileobj(response, file)

    temp_path.replace(model_path)


def ensure_model_file(model_path: Path) -> Path:
    if model_path.exists():
        return model_path

    print(f"Model file not found, downloading from:\n{MODEL_URL}")
    try:
        download_model(model_path)
    except Exception as exc:
        raise RuntimeError(
            "Failed to download the MediaPipe hand landmarker model.\n"
            f"Expected local file: {model_path}\n"
            f"Download URL: {MODEL_URL}"
        ) from exc

    return model_path


def next_timestamp_ms(previous_timestamp_ms: int) -> int:
    current_timestamp_ms = time.monotonic_ns() // 1_000_000
    if current_timestamp_ms <= previous_timestamp_ms:
        return previous_timestamp_ms + 1
    return current_timestamp_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use MediaPipe to detect hands from a webcam stream."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index to open.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the MediaPipe hand landmarker .task model file.",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        help="Maximum number of hands to track at the same time.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence value ([0.0, 1.0]) for the hand detector.",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence value ([0.0, 1.0]) for landmark tracking.",
    )
    parser.add_argument(
        "--min-hand-presence-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence value ([0.0, 1.0]) for hand presence.",
    )
    return parser.parse_args()


def draw_result(frame, detection_result) -> None:
    drawing_utils = mp.tasks.vision.drawing_utils
    drawing_styles = mp.tasks.vision.drawing_styles
    hand_connections = mp.tasks.vision.HandLandmarksConnections

    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness

    for index, hand_landmarks in enumerate(hand_landmarks_list):
        drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            hand_connections.HAND_CONNECTIONS,
            drawing_styles.get_default_hand_landmarks_style(),
            drawing_styles.get_default_hand_connections_style(),
        )

        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = max(0, int(min(x_coordinates) * frame.shape[1]))
        text_y = max(30, int(min(y_coordinates) * frame.shape[0]) - 10)

        label = f"Hand {index + 1}"
        if index < len(handedness_list) and handedness_list[index]:
            top_category = handedness_list[index][0]
            label = f"{top_category.category_name} ({top_category.score:.2f})"

        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    args = parse_args()
    model_path = ensure_model_file(args.model.resolve())

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera {args.camera}. "
            "Check whether the camera is occupied or choose another index."
        )

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=args.max_hands,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_hand_presence_confidence=args.min_hand_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            last_timestamp_ms = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read a frame from the camera.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                timestamp_ms = next_timestamp_ms(last_timestamp_ms)
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    draw_result(frame, result)

                cv2.putText(
                    frame,
                    "Press Q or ESC to quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_TITLE, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
