"""
Per-user real-time frame processor for English ASL.

MIRRORS the Arabic processor exactly:
  - Extracts hand landmarks from each frame
  - Predicts letter via XGBoost on engineered features
  - Hold-to-confirm: same letter held for ~2 seconds → appended to word
  - Auto-space: no hand detected for ~2 seconds → space inserted
  - Gesture detection: fist → del (computed from raw landmarks)

NOTE: Open palm gesture for "space" is intentionally NOT used. An open palm
IS a valid ASL handshape (B, 5, etc.) — gesture-based detection would
permanently conflict with the model. Use auto-space (hand down 2s) instead.
"""

import time
from typing import Optional

import numpy as np

from ai_core.english_model import get_english_model
from ai_core.english_pipeline import extract_hand_landmarks

HOLD_DURATION = 2.0
SPACE_TIMEOUT = 2.0

MIN_CONFIDENCE = 0.4
IGNORED_LABELS = {"nothing", "?"}

# Gesture detection thresholds
FIST_THRESHOLD = 0.25
# NOTE: No open palm threshold — an open palm IS a valid ASL handshape (B, 5).
# Space is handled via the auto-space timer (no hand for 2 seconds).

# Landmark indices
TIP_IDS = [4, 8, 12, 16, 20]
MCP_IDS = [2, 5, 9, 13, 17]


def _detect_gesture_from_raw(landmarks_flat: np.ndarray) -> str:
    """
    Detect fist gesture from raw landmark coordinates (63,).

    Returns "del" or "".
    """
    pts = landmarks_flat.reshape(21, 3)

    distances = []
    for tip_id, mcp_id in zip(TIP_IDS, MCP_IDS):
        tip = pts[tip_id]
        mcp = pts[mcp_id]
        dist = np.sqrt(
            (tip[0] - mcp[0]) ** 2
            + (tip[1] - mcp[1]) ** 2
            + (tip[2] - mcp[2]) ** 2
        )
        distances.append(dist)

    hand_size = np.sqrt(
        (pts[0, 0] - pts[9, 0]) ** 2
        + (pts[0, 1] - pts[9, 1]) ** 2
        + (pts[0, 2] - pts[9, 2]) ** 2
    )
    if hand_size < 1e-8:
        return ""

    norm_dists = [d / hand_size for d in distances]
    avg_norm = np.mean(norm_dists)

    if avg_norm < FIST_THRESHOLD:
        return "del"
    return ""


class UserEnglishState:
    def __init__(self) -> None:
        self.confirmed_word: str = ""
        self.current_letter: str = ""
        self.progress: float = 0.0
        self.last_stable_label: Optional[str] = None
        self.label_hold_start: Optional[float] = None
        self.last_hand_detected_time: Optional[float] = None

    def reset_word(self) -> None:
        self.confirmed_word = ""
        self.current_letter = ""
        self.progress = 0.0
        self.last_stable_label = None
        self.label_hold_start = None

    def undo_letter(self) -> None:
        if len(self.confirmed_word) > 0:
            self.confirmed_word = self.confirmed_word[:-1]

    def to_dict(self) -> dict:
        return {
            "letter": self.current_letter,
            "progress": round(self.progress, 4),
            "word": self.confirmed_word,
        }


class EnglishFrameProcessor:
    def __init__(self) -> None:
        self._model = get_english_model()
        self._states: dict[int, UserEnglishState] = {}

    def _get_state(self, user_id: int) -> UserEnglishState:
        if user_id not in self._states:
            self._states[user_id] = UserEnglishState()
        return self._states[user_id]

    def process_frame(self, user_id: int, frame_rgb: np.ndarray) -> dict:
        """
        Run the full pipeline on one frame (single MediaPipe call).

        Returns dict with: letter, progress, word, hand_detected,
        hold_completed, space_inserted, gesture
        """
        state = self._get_state(user_id)
        now = time.time()

        hold_completed = False
        space_inserted = False
        gesture = ""

        # 1. Extract raw landmarks (single MediaPipe call)
        landmarks = extract_hand_landmarks(frame_rgb)
        hand_detected = bool(np.any(landmarks != 0))

        # 2. Check gestures from raw landmarks (fist → del)
        if hand_detected:
            gesture = _detect_gesture_from_raw(landmarks)

            if gesture == "del":
                state.undo_letter()
                state.current_letter = "\u232b"
                state.progress = 1.0
                state.last_hand_detected_time = now
                return {
                    "letter": state.current_letter,
                    "progress": state.progress,
                    "word": state.confirmed_word,
                    "hand_detected": True,
                    "hold_completed": True,
                    "space_inserted": False,
                    "gesture": "del",
                }
            # 3. Predict via XGBoost (only if no gesture triggered)
            result = self._model.predict(landmarks)

            if result.get("status") == "success":
                predicted_label = str(result.get("translated_text", ""))
                confidence = result.get("confidence", 0.0)

                if predicted_label not in IGNORED_LABELS and confidence >= MIN_CONFIDENCE:
                    state.last_hand_detected_time = now

                    if predicted_label != state.last_stable_label:
                        state.last_stable_label = predicted_label
                        state.label_hold_start = now
                        state.progress = 0.0
                        state.current_letter = predicted_label
                    else:
                        if state.label_hold_start is not None:
                            elapsed = now - state.label_hold_start
                            state.progress = min(elapsed / HOLD_DURATION, 1.0)

                            if elapsed >= HOLD_DURATION:
                                state.confirmed_word += predicted_label
                                hold_completed = True
                                state.last_stable_label = None
                                state.label_hold_start = None
                                state.progress = 0.0
                                state.current_letter = ""
                else:
                    # Model is unsure — STILL a hand is present, so clear
                    # the letter display but DON'T treat as no-hand (which
                    # would trigger unwanted auto-space).
                    state.current_letter = ""
                    state.progress = 0.0
                    state.last_stable_label = None
                    state.label_hold_start = None

        # 4. No hand → auto-space logic
        if not hand_detected:
            state.current_letter = ""
            state.progress = 0.0
            state.last_stable_label = None
            state.label_hold_start = None

            if (state.last_hand_detected_time is not None
                    and (now - state.last_hand_detected_time) > SPACE_TIMEOUT):
                if state.confirmed_word and not state.confirmed_word.endswith(" "):
                    state.confirmed_word += " "
                    space_inserted = True
                state.last_hand_detected_time = None

        return {
            "letter": state.current_letter,
            "progress": state.progress,
            "word": state.confirmed_word,
            "hand_detected": hand_detected,
            "hold_completed": hold_completed,
            "space_inserted": space_inserted,
            "gesture": gesture,
        }

    def reset_word(self, user_id: int) -> str:
        state = self._get_state(user_id)
        word = state.confirmed_word
        state.reset_word()
        return word

    def undo_letter(self, user_id: int) -> str:
        state = self._get_state(user_id)
        state.undo_letter()
        return state.confirmed_word

    def get_word(self, user_id: int) -> str:
        return self._get_state(user_id).confirmed_word


_PROCESSOR: Optional[EnglishFrameProcessor] = None


def get_english_processor():
    global _PROCESSOR
    if _PROCESSOR is None:
        _PROCESSOR = EnglishFrameProcessor()
    return _PROCESSOR
