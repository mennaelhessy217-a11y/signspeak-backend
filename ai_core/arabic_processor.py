"""
Per-user real-time frame processor for Arabic sign language translation.

Mirrors the logic from the test app (test/App.py):
  - Single-frame prediction
  - Hold-to-confirm: same letter held for ~2 seconds → appended to word
  - Auto-space: no hand detected for ~2 seconds → space inserted
  - Word accumulation
"""

import time
from typing import Optional

import numpy as np

from ai_core.arabic_model import get_arabic_model
from ai_core.arabic_pipeline import extract_hand_landmarks

# ---------------------------------------------------------------------------
# Tunables (mirror the test app constants)
# ---------------------------------------------------------------------------
HOLD_DURATION = 2.0     # seconds to hold a stable letter before committing
SPACE_TIMEOUT = 2.0     # seconds of no hand before inserting a space


class UserArabicState:
    """Per-user mutable state that mirrors the test app's global variables."""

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


class ArabicFrameProcessor:
    """
    Processes a single video frame for a given user and updates their
    per-user state (hold-to-confirm, word building, auto-space).

    Usage:
        processor = ArabicFrameProcessor()
        result = processor.process_frame(user_id=42, frame_rgb=...)
    """

    def __init__(self) -> None:
        self._model = get_arabic_model()
        # user_id → UserArabicState
        self._states: dict[int, UserArabicState] = {}

    def _get_state(self, user_id: int) -> UserArabicState:
        if user_id not in self._states:
            self._states[user_id] = UserArabicState()
        return self._states[user_id]

    def process_frame(self, user_id: int, frame_rgb: np.ndarray) -> dict:
        """
        Run the full test-app loop on one frame.

        Returns a dict with keys:
          letter, progress, word, hand_detected, hold_completed, space_inserted
        """
        state = self._get_state(user_id)
        now = time.time()

        # 1. Extract landmarks
        landmarks = extract_hand_landmarks(frame_rgb)
        hand_detected = bool(np.any(landmarks != 0))

        hold_completed = False
        space_inserted = False

        if hand_detected:
            # 2. Predict letter from single-frame landmarks
            result = self._model.predict(landmarks)  # (63,) → single frame
            predicted_label: str = ""
            if result.get("status") == "success":
                predicted_label = str(result.get("translated_text", ""))

            # 3. Map predicted label back to the English class name so we can
            #    track label *stability* reliably.
            #
            #    The model output already returns the Arabic character directly,
            #    which is fine for display. We use the English class name (from
            #    the top-1 prediction's original key) for stability tracking.
            class_name = self._english_label(predicted_label)
            current_arabic = predicted_label

            # Update the hand-detected timestamp
            state.last_hand_detected_time = now

            if class_name != state.last_stable_label:
                # Label changed → reset hold timer
                state.last_stable_label = class_name
                state.label_hold_start = now
                state.progress = 0.0
                state.current_letter = current_arabic
            else:
                # Same label → check hold duration
                if state.label_hold_start is not None:
                    elapsed = now - state.label_hold_start
                    state.progress = min(elapsed / HOLD_DURATION, 1.0)

                    if elapsed >= HOLD_DURATION:
                        # Commit letter to word
                        state.confirmed_word += current_arabic
                        hold_completed = True
                        # Reset hold tracker
                        state.last_stable_label = None
                        state.label_hold_start = None
                        state.progress = 0.0
                        state.current_letter = ""
        else:
            # No hand detected — auto-space logic
            state.current_letter = ""
            state.progress = 0.0
            state.last_stable_label = None
            state.label_hold_start = None

            if (
                state.last_hand_detected_time is not None
                and (now - state.last_hand_detected_time) > SPACE_TIMEOUT
            ):
                if state.confirmed_word and not state.confirmed_word.endswith(" "):
                    state.confirmed_word += " "
                    space_inserted = True
                state.last_hand_detected_time = None  # prevent repeated spaces

        return {
            "letter": state.current_letter,
            "progress": state.progress,
            "word": state.confirmed_word,
            "hand_detected": hand_detected,
            "hold_completed": hold_completed,
            "space_inserted": space_inserted,
        }

    def _english_label(self, arabic_char: str) -> str:
        """Reverse-lookup the English class name from the Arabic character."""
        labels = self._model.labels if hasattr(self._model, "labels") else {}
        rev = {v: k for k, v in labels.items()}
        return rev.get(arabic_char, arabic_char)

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


# Singleton
_PROCESSOR: Optional[ArabicFrameProcessor] = None


def get_arabic_processor() -> ArabicFrameProcessor:
    global _PROCESSOR
    if _PROCESSOR is None:
        _PROCESSOR = ArabicFrameProcessor()
    return _PROCESSOR
