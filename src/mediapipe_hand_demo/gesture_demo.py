import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp

from .app import DEFAULT_MODEL_PATH, ensure_model_file, next_timestamp_ms

WINDOW_TITLE = "MediaPipe Hand Gesture Example"
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class GesturePrediction:
    count: int
    gesture_name: str
    pattern: tuple[int, int, int, int, int]
    handedness: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize simple finger-count and named hand gestures."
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


def distance(point_a, point_b) -> float:
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def is_thumb_extended(hand_landmarks) -> bool:
    wrist = hand_landmarks[0]
    thumb_ip = hand_landmarks[3]
    thumb_tip = hand_landmarks[4]
    index_mcp = hand_landmarks[5]
    middle_mcp = hand_landmarks[9]
    ring_mcp = hand_landmarks[13]
    pinky_mcp = hand_landmarks[17]

    palm_center_x = (
        wrist.x + index_mcp.x + middle_mcp.x + ring_mcp.x + pinky_mcp.x
    ) / 5.0
    tip_outside_palm = abs(thumb_tip.x - palm_center_x) > abs(thumb_ip.x - palm_center_x)
    tip_farther_from_index = distance(thumb_tip, index_mcp) > distance(thumb_ip, index_mcp) * 1.10
    tip_farther_from_wrist = distance(thumb_tip, wrist) > distance(thumb_ip, wrist) * 1.05

    return tip_outside_palm and tip_farther_from_index and tip_farther_from_wrist


def is_finger_extended(hand_landmarks, mcp_index: int, pip_index: int, tip_index: int) -> bool:
    mcp = hand_landmarks[mcp_index]
    pip = hand_landmarks[pip_index]
    tip = hand_landmarks[tip_index]
    return tip.y < pip.y < mcp.y


def get_finger_pattern(hand_landmarks) -> tuple[int, int, int, int, int]:
    thumb = int(is_thumb_extended(hand_landmarks))
    index = int(is_finger_extended(hand_landmarks, 5, 6, 8))
    middle = int(is_finger_extended(hand_landmarks, 9, 10, 12))
    ring = int(is_finger_extended(hand_landmarks, 13, 14, 16))
    pinky = int(is_finger_extended(hand_landmarks, 17, 18, 20))
    return (thumb, index, middle, ring, pinky)


def classify_gesture(hand_landmarks, handedness: str) -> GesturePrediction:
    pattern = get_finger_pattern(hand_landmarks)
    count = sum(pattern)

    gesture_names = {
        (0, 0, 0, 0, 0): "fist",
        (0, 1, 0, 0, 0): "point",
        (0, 1, 1, 0, 0): "victory",
        (0, 1, 1, 1, 0): "three",
        (1, 1, 1, 0, 0): "three_alt",
        (0, 1, 1, 1, 1): "four",
        (1, 1, 1, 1, 0): "four_alt",
        (1, 1, 1, 1, 1): "open_palm",
        (1, 0, 0, 0, 0): "thumb",
        (1, 1, 0, 0, 0): "gun",
        (0, 1, 0, 0, 1): "rock",
        (1, 0, 0, 0, 1): "call_me",
        (1, 1, 0, 0, 1): "spiderman",
    }

    gesture_name = gesture_names.get(pattern, f"custom_{''.join(map(str, pattern))}")
    if pattern == (1, 0, 0, 0, 0) and hand_landmarks[4].y < hand_landmarks[2].y:
        gesture_name = "thumbs_up"

    return GesturePrediction(
        count=count,
        gesture_name=gesture_name,
        pattern=pattern,
        handedness=handedness,
    )


def draw_label_block(frame, left: int, top: int, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    padding = 8
    line_height = 24

    widths = []
    for line in lines:
        (text_width, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        widths.append(text_width)

    box_width = max(widths, default=0) + padding * 2
    box_height = line_height * len(lines) + padding * 2

    x1 = max(0, left)
    y1 = max(0, top)
    x2 = min(frame.shape[1] - 1, x1 + box_width)
    y2 = min(frame.shape[0] - 1, y1 + box_height)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (32, 32, 32), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for index, line in enumerate(lines):
        baseline_y = y1 + padding + 18 + index * line_height
        cv2.putText(
            frame,
            line,
            (x1 + padding, baseline_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def draw_gesture_result(frame, detection_result) -> None:
    drawing_utils = mp.tasks.vision.drawing_utils
    drawing_styles = mp.tasks.vision.drawing_styles
    hand_connections = mp.tasks.vision.HandLandmarksConnections

    for index, hand_landmarks in enumerate(detection_result.hand_landmarks):
        drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            hand_connections.HAND_CONNECTIONS,
            drawing_styles.get_default_hand_landmarks_style(),
            drawing_styles.get_default_hand_connections_style(),
        )

        handedness = "Unknown"
        if index < len(detection_result.handedness) and detection_result.handedness[index]:
            handedness = detection_result.handedness[index][0].category_name

        prediction = classify_gesture(hand_landmarks, handedness)
        min_x = min(landmark.x for landmark in hand_landmarks)
        min_y = min(landmark.y for landmark in hand_landmarks)

        left = int(min_x * frame.shape[1])
        top = max(0, int(min_y * frame.shape[0]) - 90)
        pattern_text = " ".join(str(bit) for bit in prediction.pattern)
        lines = [
            f"{prediction.handedness} | count={prediction.count}",
            f"gesture={prediction.gesture_name}",
            f"T I M R P: {pattern_text}",
        ]
        draw_label_block(frame, left, top, lines)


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
                    draw_gesture_result(frame, result)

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
