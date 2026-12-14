import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def create_landmarker(model_path):

    base_options = python.BaseOptions(
        model_asset_path=str(model_path)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.HandLandmarker.create_from_options(
        options
    )


def frame_to_mp_image(frame):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    return mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


def landmarks_to_features(hand_landmarks):

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand_landmarks
        ],
        dtype=np.float32
    )

    # ----------------------------------------
    # Make wrist the origin
    # ----------------------------------------

    points -= points[0]

    # ----------------------------------------
    # Normalize hand size
    # ----------------------------------------

    scale = np.max(
        np.linalg.norm(
            points[:, :2],
            axis=1
        )
    )

    if scale < 1e-6:
        scale = 1.0

    points /= scale

    # 21 landmarks × 3 coordinates = 63 features
    return points.flatten()


def draw_landmarks(frame, hand_landmarks):

    h, w = frame.shape[:2]

    connections = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),

        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),

        (5, 9),
        (9, 10),
        (10, 11),
        (11, 12),

        (9, 13),
        (13, 14),
        (14, 15),
        (15, 16),

        (13, 17),
        (17, 18),
        (18, 19),
        (19, 20),

        (0, 17),
    ]

    # Points
    for landmark in hand_landmarks:

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        cv2.circle(
            frame,
            (x, y),
            4,
            (0, 255, 0),
            -1
        )

    # Connections
    for a, b in connections:

        x1 = int(hand_landmarks[a].x * w)
        y1 = int(hand_landmarks[a].y * h)

        x2 = int(hand_landmarks[b].x * w)
        y2 = int(hand_landmarks[b].y * h)

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 255, 255),
            2
        )


def put_text(
    frame,
    text,
    y,
    scale=0.7
):

    cv2.putText(
        frame,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )