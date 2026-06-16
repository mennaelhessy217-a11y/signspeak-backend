import json
import os
from pathlib import Path

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SCALER_PATH = os.path.join(BASE_DIR, "new", "scaler.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "new", "random_forest_model.pkl")
LABELS_PATH = os.path.join(BASE_DIR, "ai_core", "arabic_labels.json")


class ArabicModel:
    def __init__(self):
        self.scaler = None
        self.model = None
        self.labels = {}

        if not os.path.exists(SCALER_PATH):
            print(f"[WARN] Arabic scaler not found at {SCALER_PATH}")
            return
        if not os.path.exists(MODEL_PATH):
            print(f"[WARN] Arabic model not found at {MODEL_PATH}")
            return

        self.scaler = joblib.load(SCALER_PATH)
        self.model = joblib.load(MODEL_PATH)
        self.labels = self._load_labels()
        print(f"[OK] Arabic model loaded ({len(self.model.classes_)} classes)")

    def _load_labels(self):
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def predict(self, features: np.ndarray) -> dict:
        """
        Predict Arabic letter from hand landmark features.

        Accepts:
        - (63,) single feature vector (from video endpoint)
        - (N, 63) batch of feature vectors (from frame buffer)

        For batches, each frame is predicted independently and the
        probability distributions are averaged — producing far more
        confident results than averaging raw landmarks.
        """
        if self.model is None or self.scaler is None:
            return {"status": "error", "message": "Arabic model not loaded"}

        if features.ndim == 1:
            features = features.reshape(1, -1)

        features = features.astype(np.float32)
        features_scaled = self.scaler.transform(features)

        probs = self.model.predict_proba(features_scaled)  # (N, 31) or (1, 31)
        avg_probs = np.mean(probs, axis=0)                  # (31,)

        top5_idx = np.argsort(avg_probs)[::-1][:5]

        top_predictions = []
        for i in top5_idx:
            class_name = self.model.classes_[i]
            arabic = self.labels.get(class_name, class_name)
            top_predictions.append({
                "word": arabic,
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


def get_arabic_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = ArabicModel()
    return _MODEL
