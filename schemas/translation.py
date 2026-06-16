from pydantic import BaseModel
from typing import List, Optional


class TopPrediction(BaseModel):
    word: str
    confidence: float


# ---------------------------------------------------------------------------
# Arabic Sign Language
# ---------------------------------------------------------------------------


class ArabicFrameStatus(BaseModel):
    status: str = "collecting"
    frames_collected: int = 0
    total_needed: int = 10
    hand_detected: bool = False


class ArabicTranslationResponse(BaseModel):
    status: str = "success"
    translated_text: str
    confidence: float
    top_predictions: List[TopPrediction]
    frames_used: int


class ArabicProcessFrameResponse(BaseModel):
    """Response from /arabic/process-frame."""
    letter: str = ""
    progress: float = 0.0
    word: str = ""
    hand_detected: bool = False
    hold_completed: bool = False
    space_inserted: bool = False


class ArabicWordResponse(BaseModel):
    word: str = ""


class ArabicSpeakResponse(BaseModel):
    status: str
    message: str = ""


# ---------------------------------------------------------------------------
# English ASL (27 classes: A–Z + nothing, XGBoost on landmarks)
# ---------------------------------------------------------------------------


class EnglishTranslationResponse(BaseModel):
    """Response from English single-frame prediction."""
    status: str = "success"
    translated_text: str = ""
    confidence: float = 0.0
    top_predictions: List[TopPrediction] = []
    hand_detected: bool = False


class EnglishProcessFrameResponse(BaseModel):
    """Response from /english/process-frame."""
    letter: str = ""
    progress: float = 0.0
    word: str = ""
    hand_detected: bool = False
    hold_completed: bool = False
    space_inserted: bool = False
    gesture: str = ""


class EnglishWordResponse(BaseModel):
    word: str = ""
