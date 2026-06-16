"""
English ASL Pipeline — Hand Landmark Extraction + Feature Engineering.

MIRRORS the Arabic pipeline exactly:
  1. Extract 21 hand landmarks (63 features: x, y, z) via MediaPipe Hand Landmarker
  2. Apply the same feature engineering used during training
  3. Return engineered feature vector ready for StandardScaler + XGBoost

This pipeline is IDENTICAL to arabic_pipeline.py for landmark extraction,
plus the feature engineering step that transforms raw landmarks into a rich
feature vector (joint angles, finger flexion, pairwise distances, etc.).
"""

import os

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HAND_LANDMARKER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "hand_landmarker.task"
)

_DETECTOR = None

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_MCP = [2, 5, 9, 13, 17]

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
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

    EXACT same function as Backend/ai_core/arabic_pipeline.py.

    Returns (63,) array with raw absolute x,y,z coordinates,
    or zeros if no hand detected.
    """
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = _get_detector().detect(mp_image)

    frame_data = np.zeros(63, dtype=np.float32)
    if result.hand_landmarks and result.handedness:
        confidence = result.handedness[0][0].score
        if confidence >= 0.5:
            hand_landmarks = result.hand_landmarks[0]
            landmarks = []
            for lm in hand_landmarks:
                landmarks.extend([lm.x, lm.y, lm.z])
            frame_data = np.array(landmarks, dtype=np.float32)
    return frame_data


def engineer_features(landmarks_flat: np.ndarray) -> np.ndarray:
    """
    Transform raw 63 landmark features into a rich engineered feature vector.

    Must match EXACTLY the feature engineering in the Colab notebook.
    This function runs on each frame during live video processing.

    Feature groups:
      1. Raw landmarks (63)
      2. Wrist-relative coordinates (63)
      3. Hand size (1)
      4. Scale-normalized coordinates (63)
      5. Finger flexion ratios (5)
      6. Finger extension ratios (5)
      7. Bone angles (15)
      8. Fingertip pairwise distances (10)
      9. Fingertip spread (2)
      10. Palm center offset (3)

    Total: ~230 features
    """
    pts = landmarks_flat.reshape(21, 3)
    features = []

    # 1. Raw landmarks
    features.extend(landmarks_flat.tolist())

    # 2. Wrist-relative
    wrist = pts[0]
    pts_relative = pts - wrist
    features.extend(pts_relative.flatten().tolist())

    # 3. Hand size
    hand_size = float(np.linalg.norm(pts[9] - pts[0]) + 1e-8)
    features.append(hand_size)

    # 4. Scale-normalized
    pts_normalized = pts_relative / hand_size
    features.extend(pts_normalized.flatten().tolist())

    # 5. Finger flexion ratios
    for tip_idx, mcp_idx in zip(FINGER_TIPS, FINGER_MCP):
        dist = float(np.linalg.norm(pts[tip_idx] - pts[mcp_idx]))
        features.append(dist / hand_size)

    # 6. Finger extension ratios
    for tip_idx in FINGER_TIPS:
        dist = float(np.linalg.norm(pts[tip_idx] - wrist))
        features.append(dist / hand_size)

    # 7. Bone angles
    for (a_idx, b_idx), (b_idx2, c_idx) in zip(BONES[:-1], BONES[1:]):
        if b_idx != b_idx2:
            continue
        ba = pts[a_idx] - pts[b_idx]
        bc = pts[c_idx] - pts[b_idx]
        denom = float(np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        cos_angle = float(np.dot(ba, bc) / denom)
        features.append(cos_angle)

    # 8. Pairwise distances between fingertips
    for i in range(5):
        for j in range(i + 1, 5):
            dist = float(np.linalg.norm(pts[FINGER_TIPS[i]] - pts[FINGER_TIPS[j]]))
            features.append(dist / hand_size)

    # 9. Fingertip spread
    tip_positions = pts[FINGER_TIPS]
    features.append(float(np.std(tip_positions[:, 0])))
    features.append(float(np.std(tip_positions[:, 1])))

    # 10. Palm center offset
    palm_center = np.mean(pts[FINGER_MCP], axis=0)
    features.extend(((palm_center - wrist) / hand_size).tolist())

    return np.array(features, dtype=np.float32)
