"""
English ASL Model — XGBoost on engineered hand landmarks.

MIRRORS the Arabic model architecture exactly:
  - Loads a joblib model + StandardScaler
  - Input: (63,) raw landmark features (21 points × xyz)
  - Runs feature engineering → scaler → XGBoost predict
  - Output: 27 classes (A–Z + nothing)
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np

from ai_core.english_pipeline import engineer_features

BASE_DIR = Path(__file__).resolve().parent.parent
SCALER_PATH = os.path.join(BASE_DIR, "models", "english_scaler.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "models", "english_model.pkl")
LABELS_PATH = os.path.join(BASE_DIR, "ai_core", "english_labels.json")


class EnglishModel:
    def __init__(self):
        self.scaler = None
        self.model = None
        self.labels: dict[str, str] = {}

        if not os.path.exists(SCALER_PATH):
            print(f"[WARN] English scaler not found at {SCALER_PATH}")
            return
        if not os.path.exists(MODEL_PATH):
            print(f"[WARN] English model not found at {MODEL_PATH}")
            return

        self.scaler = joblib.load(SCALER_PATH)
        self.model = joblib.load(MODEL_PATH)
        self.labels = self._load_labels()
        print(f"[OK] English model loaded (27 classes, XGBoost)")

    def _load_labels(self) -> dict[str, str]:
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def predict(self, features: np.ndarray) -> dict:
        """
        Predict English ASL letter from hand landmark features.

        Accepts:
        - (63,) single feature vector (raw landmarks: 21 pts × xyz)
        - (N, 63) batch of feature vectors

        For batches, each frame is predicted independently and the
        probabilities are averaged — producing far more confident
        results than averaging raw landmarks.

        Returns dict with: status, translated_text, confidence,
        top_predictions, frames_used
        """
        if self.model is None or self.scaler is None:
            return {"status": "error", "message": "English model not loaded"}

        if features.ndim == 1:
            features = features.reshape(1, -1)

        features = features.astype(np.float32)

        # Apply feature engineering (same as training)
        engineered = np.array([engineer_features(f) for f in features])
        engineered_scaled = self.scaler.transform(engineered)

        probs = self.model.predict_proba(engineered_scaled)
        avg_probs = np.mean(probs, axis=0)

        top5_idx = np.argsort(avg_probs)[::-1][:5]

        top_predictions = []
        for i in top5_idx:
            class_name = str(self.model.classes_[i])
            label = self.labels.get(class_name, class_name)
            top_predictions.append({
                "word": label,
                "confidence": round(float(avg_probs[i]), 4),
            })

        best = top_predictions[0]
        return {
            "status": "success",
            "translated_text": best["word"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "frames_used": features.shape[0],
        }


_MODEL = None


def get_english_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = EnglishModel()
    return _MODEL
