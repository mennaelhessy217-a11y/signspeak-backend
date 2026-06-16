import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HAND_LANDMARKER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "hand_landmarker.task"
)

_DETECTOR = None


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _DETECTOR = vision.HandLandmarker.create_from_options(options)
    return _DETECTOR


def extract_hand_landmarks(frame_rgb: np.ndarray) -> np.ndarray:
    """
    Extract 21 hand landmarks (63 features) from an RGB frame.

    Returns (63,) array with raw absolute x,y,z coordinates
    (matching the test/App.py approach that the model was trained on),
    or zeros if no hand detected.
    """
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = _get_detector().detect(mp_image)

    frame_data = np.zeros(63, dtype=np.float32)
    if result.hand_landmarks and result.handedness:
        confidence = result.handedness[0][0].score
        if confidence >= 0.5:
            hand_landmarks = result.hand_landmarks[0]
            # Raw absolute x,y,z coordinates — exactly as the test app does
            landmarks = []
            for lm in hand_landmarks:
                landmarks.extend([lm.x, lm.y, lm.z])
            frame_data = np.array(landmarks, dtype=np.float32)
    return frame_data


def process_video_arabic(video_path: str) -> np.ndarray:
    """
    Process a video file and return the mean 63-feature vector across all
    hand-detected frames.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    all_features = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        features = extract_hand_landmarks(frame_rgb)
        if np.any(features != 0):
            all_features.append(features)

    cap.release()
    print(f"[Arabic] Hand detected in {len(all_features)} / {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames")

    if not all_features:
        return np.zeros((1, 63), dtype=np.float32)

    return np.array(all_features, dtype=np.float32)
