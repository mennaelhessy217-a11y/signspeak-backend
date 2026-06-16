import base64
import json
import os
import time
from datetime import datetime, timezone
from typing import Annotated, Generator

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ai_core.arabic_model import get_arabic_model
from ai_core.arabic_pipeline import (
    extract_hand_landmarks,
    process_video_arabic,
)
from ai_core.arabic_processor import get_arabic_processor
from ai_core.english_model import get_english_model
from ai_core.english_processor import get_english_processor

from core.database import get_db
from models.user import User, TranslationHistory
from core.dependencies import get_current_user
from schemas.translation import (
    ArabicFrameStatus,
    ArabicProcessFrameResponse,
    ArabicSpeakResponse,
    ArabicTranslationResponse,
    ArabicWordResponse,
    EnglishProcessFrameResponse,
    EnglishTranslationResponse,
    EnglishWordResponse,
    TopPrediction,
)

router = APIRouter()

DbDep = Annotated[Session, Depends(get_db)]
CurrentUserDep = Annotated[User, Depends(get_current_user)]

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

# Arabic Model (hand landmarks → RandomForest, 31 Arabic letters)
try:
    arabic_model = get_arabic_model()
except Exception as e:
    print(f"[ERROR] Arabic model not loaded: {e}")
    arabic_model = None

# Arabic Real-time Frame Processor (hold-to-confirm, word building)
try:
    arabic_processor = get_arabic_processor()
except Exception as e:
    print(f"[ERROR] Arabic processor not loaded: {e}")
    arabic_processor = None

# English ASL Model (XGBoost on engineered landmarks, 27 classes: A-Z + nothing)
try:
    english_model = get_english_model()
except Exception as e:
    print(f"[WARN] English model not loaded: {e}")
    english_model = None

# English Real-time Frame Processor (hold-to-confirm, word building)
try:
    english_processor = get_english_processor()
except Exception as e:
    print(f"[WARN] English processor not loaded: {e}")
    english_processor = None

# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _save_translation_history(db: Session, user_id: int, translated_text: str):
    new_record = TranslationHistory(
        user_id=user_id,
        translated_text=translated_text,
    )
    db.add(new_record)
    db.commit()


def _save_arabic_word_history(db: Session, user_id: int, word: str):
    """Save an Arabic word to history with prefix replacement."""
    latest = (
        db.query(TranslationHistory)
        .filter(TranslationHistory.user_id == user_id)
        .order_by(TranslationHistory.created_at.desc())
        .first()
    )

    if latest is not None:
        latest_text = latest.translated_text or ""
        if word.startswith(latest_text):
            latest.translated_text = word
            latest.created_at = datetime.now(timezone.utc)
            db.commit()
            return

    new_record = TranslationHistory(
        user_id=user_id,
        translated_text=word,
    )
    db.add(new_record)
    db.commit()


def _save_english_word_history(db: Session, user_id: int, word: str):
    """Save an English word to history with prefix replacement."""
    latest = (
        db.query(TranslationHistory)
        .filter(TranslationHistory.user_id == user_id)
        .order_by(TranslationHistory.created_at.desc())
        .first()
    )

    if latest is not None:
        latest_text = latest.translated_text or ""
        if word.startswith(latest_text):
            latest.translated_text = word
            latest.created_at = datetime.now(timezone.utc)
            db.commit()
            return

    new_record = TranslationHistory(
        user_id=user_id,
        translated_text=word,
    )
    db.add(new_record)
    db.commit()


# ---------------------------------------------------------------------------
# Arabic Sign Language (31 Arabic letters, hand landmarks → RandomForest)
# ---------------------------------------------------------------------------

ARABIC_BUFFER_TARGET = 15
_arabic_frame_buffers: dict[int, list] = {}


@router.post("/arabic/video", response_model=ArabicTranslationResponse)
async def translate_arabic_video(
    db: DbDep,
    current_user: CurrentUserDep,
    file: UploadFile = File(...),
):
    if arabic_model is None or arabic_model.model is None:
        raise HTTPException(status_code=503, detail="Arabic model not available")

    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    try:
        features = process_video_arabic(temp_path)
        result = arabic_model.predict(features)

        if result["status"] != "success":
            raise HTTPException(status_code=500, detail=result.get("message", "Arabic inference failed"))

        try:
            new_record = TranslationHistory(
                user_id=current_user.id,
                translated_text=result["translated_text"],
            )
            db.add(new_record)
            db.commit()
        except Exception as db_err:
            print(f"[WARN] Database Error (arabic/video): {db_err}")
            db.rollback()

        return ArabicTranslationResponse(
            status="success",
            translated_text=result["translated_text"],
            confidence=result["confidence"],
            top_predictions=[
                TopPrediction(word=p["word"], confidence=p["confidence"])
                for p in result["top_predictions"]
            ],
            frames_used=0,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@router.post("/arabic/frame")
async def translate_arabic_frame(
    db: DbDep,
    current_user: CurrentUserDep,
    file: UploadFile = File(...),
):
    if arabic_model is None or arabic_model.model is None:
        raise HTTPException(status_code=503, detail="Arabic model not available")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image")

    arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    landmarks = extract_hand_landmarks(frame_rgb)
    hand_detected = bool(np.any(landmarks != 0))

    uid = current_user.id
    if uid not in _arabic_frame_buffers:
        _arabic_frame_buffers[uid] = []

    buf = _arabic_frame_buffers[uid]
    if hand_detected:
        buf.append(landmarks)

    collected = len(buf)
    if collected >= ARABIC_BUFFER_TARGET:
        features = np.stack(buf, axis=0).astype(np.float32)
        _arabic_frame_buffers.pop(uid, None)

        result = arabic_model.predict(features)
        if result["status"] != "success":
            raise HTTPException(status_code=500, detail=result.get("message", "Arabic inference failed"))

        try:
            _save_translation_history(db, uid, result["translated_text"])
        except Exception as db_err:
            print(f"[WARN] Database Error (arabic/frame): {db_err}")
            db.rollback()

        return ArabicTranslationResponse(
            status="success",
            translated_text=result["translated_text"],
            confidence=result["confidence"],
            top_predictions=[
                TopPrediction(word=p["word"], confidence=p["confidence"])
                for p in result["top_predictions"]
            ],
            frames_used=collected,
        )

    return ArabicFrameStatus(
        status="collecting",
        frames_collected=collected,
        total_needed=ARABIC_BUFFER_TARGET,
        hand_detected=hand_detected,
    )


# ---------------------------------------------------------------------------
# Real-time Arabic processing (hold-to-confirm, word building)
# ---------------------------------------------------------------------------


@router.post("/arabic/process-frame", response_model=ArabicProcessFrameResponse)
def process_arabic_frame(
    db: DbDep,
    current_user: CurrentUserDep,
    file: UploadFile = File(...),
):
    """Process a single JPEG frame through the Arabic real-time pipeline."""
    if arabic_processor is None:
        raise HTTPException(status_code=503, detail="Arabic processor not available")

    contents = file.file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid JPEG image")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = arabic_processor.process_frame(current_user.id, frame_rgb)

    if result["hold_completed"] or result["space_inserted"]:
        word = (result["word"] or "").strip()
        if word:
            _save_arabic_word_history(db, current_user.id, word)

    return ArabicProcessFrameResponse(
        letter=result["letter"],
        progress=result["progress"],
        word=result["word"],
        hand_detected=result["hand_detected"],
        hold_completed=result["hold_completed"],
        space_inserted=result["space_inserted"],
    )


@router.post("/arabic/reset-word", response_model=ArabicWordResponse)
def reset_arabic_word(current_user: CurrentUserDep):
    """Reset the confirmed word for the current user."""
    if arabic_processor is None:
        raise HTTPException(status_code=503, detail="Arabic processor not available")
    arabic_processor.reset_word(current_user.id)
    return ArabicWordResponse(word="")


@router.post("/arabic/undo", response_model=ArabicWordResponse)
def undo_arabic_letter(current_user: CurrentUserDep):
    """Remove the last character from the confirmed word."""
    if arabic_processor is None:
        raise HTTPException(status_code=503, detail="Arabic processor not available")
    word = arabic_processor.undo_letter(current_user.id)
    return ArabicWordResponse(word=word)


@router.post("/arabic/speak", response_model=ArabicSpeakResponse)
def speak_arabic_word(current_user: CurrentUserDep):
    """Return the current user's confirmed word for on-device TTS."""
    if arabic_processor is None:
        raise HTTPException(status_code=503, detail="Arabic processor not available")

    word = arabic_processor.get_word(current_user.id)
    if not word.strip():
        raise HTTPException(status_code=400, detail="No word to speak")

    return ArabicSpeakResponse(
        status="success",
        message=word.strip(),
    )


# ---------------------------------------------------------------------------
# English ASL (27 classes: A–Z + nothing, XGBoost on hand landmarks)
# ---------------------------------------------------------------------------


@router.post("/english/frame", response_model=EnglishTranslationResponse)
async def translate_english_frame(
    db: DbDep,
    current_user: CurrentUserDep,
    file: UploadFile = File(...),
):
    """Predict ASL letter from a single JPEG frame using the landmark model."""
    if english_model is None or english_model.model is None:
        raise HTTPException(status_code=503, detail="English model not available")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image")

    arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    landmarks = extract_hand_landmarks(frame_rgb)

    if not np.any(landmarks != 0):
        return EnglishTranslationResponse(
            status="success",
            translated_text="nothing",
            confidence=0.0,
            top_predictions=[],
            hand_detected=False,
        )

    result = english_model.predict(landmarks)

    if result["status"] != "success":
        raise HTTPException(status_code=500, detail=result.get("message", "English inference failed"))

    hand_detected = result["translated_text"] not in ("nothing", "?")

    try:
        if hand_detected:
            _save_translation_history(db, current_user.id, result["translated_text"])
    except Exception as db_err:
        print(f"[WARN] Database Error (english/frame): {db_err}")
        db.rollback()

    return EnglishTranslationResponse(
        status="success",
        translated_text=result["translated_text"],
        confidence=result["confidence"],
        top_predictions=[
            TopPrediction(word=p["word"], confidence=p["confidence"])
            for p in result["top_predictions"]
        ],
        hand_detected=hand_detected,
    )


@router.post("/english/process-frame", response_model=EnglishProcessFrameResponse)
def process_english_frame(
    db: DbDep,
    current_user: CurrentUserDep,
    file: UploadFile = File(...),
):
    """Process a single JPEG frame through the English ASL real-time pipeline."""
    if english_processor is None:
        raise HTTPException(status_code=503, detail="English processor not available")

    contents = file.file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid JPEG image")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = english_processor.process_frame(current_user.id, frame_rgb)

    if result["hold_completed"] or result["space_inserted"]:
        word = (result["word"] or "").strip()
        if word:
            _save_english_word_history(db, current_user.id, word)

    return EnglishProcessFrameResponse(
        letter=result["letter"],
        progress=result["progress"],
        word=result["word"],
        hand_detected=result["hand_detected"],
        hold_completed=result["hold_completed"],
        space_inserted=result["space_inserted"],
        gesture=result.get("gesture", ""),
    )


@router.post("/english/reset-word", response_model=EnglishWordResponse)
def reset_english_word(current_user: CurrentUserDep):
    """Reset the confirmed word for the current user."""
    if english_processor is None:
        raise HTTPException(status_code=503, detail="English processor not available")
    english_processor.reset_word(current_user.id)
    return EnglishWordResponse(word="")


@router.post("/english/undo", response_model=EnglishWordResponse)
def undo_english_letter(current_user: CurrentUserDep):
    """Remove the last character from the confirmed word."""
    if english_processor is None:
        raise HTTPException(status_code=503, detail="English processor not available")
    word = english_processor.undo_letter(current_user.id)
    return EnglishWordResponse(word=word)


@router.post("/english/speak", response_model=ArabicSpeakResponse)
def speak_english_word(current_user: CurrentUserDep):
    """Return the current user's confirmed word for on-device TTS."""
    if english_processor is None:
        raise HTTPException(status_code=503, detail="English processor not available")

    word = english_processor.get_word(current_user.id)
    if not word.strip():
        raise HTTPException(status_code=400, detail="No word to speak")

    return ArabicSpeakResponse(
        status="success",
        message=word.strip(),
    )


# ---------------------------------------------------------------------------
# SSE streaming endpoint — Arabic webcam feed
# ---------------------------------------------------------------------------

_sse_cap: cv2.VideoCapture | None = None

_sse_letter = ""
_sse_word = ""
_sse_last_stable_label: str | None = None
_sse_label_hold_start: float | None = None
_sse_last_hand_time: float | None = None


def _generate_frames() -> Generator[str, None, None]:
    """Generator that streams Arabic real-time processing via SSE."""
    global _sse_cap, _sse_letter, _sse_word, _sse_last_stable_label, _sse_label_hold_start, _sse_last_hand_time

    if _sse_cap is None or not _sse_cap.isOpened():
        _sse_cap = cv2.VideoCapture(0)

    if not _sse_cap.isOpened():
        yield f"data: {json.dumps({'error': 'Could not open camera'})}\n\n"
        return

    _sse_letter = ""
    _sse_word = ""
    _sse_last_stable_label = None
    _sse_label_hold_start = None
    _sse_last_hand_time = None

    hold_duration = 2.0
    space_timeout = 2.0

    if arabic_model is None or arabic_model.model is None or arabic_model.scaler is None:
        yield f"data: {json.dumps({'error': 'Arabic model not loaded'})}\n\n"
        return

    scaler = arabic_model.scaler
    clf = arabic_model.model

    try:
        while True:
            success, frame = _sse_cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            landmarks = extract_hand_landmarks(rgb_frame)
            hand_detected = bool(np.any(landmarks != 0))

            progress = 0.0

            if hand_detected:
                _sse_last_hand_time = time.time()

                input_data = landmarks.reshape(1, -1)
                scaled_input = scaler.transform(input_data)
                predicted_label = str(clf.predict(scaled_input)[0]).strip().capitalize()
                current_arabic = arabic_model.labels.get(predicted_label, "?")
                _sse_letter = current_arabic

                now = time.time()
                if predicted_label != _sse_last_stable_label:
                    _sse_last_stable_label = predicted_label
                    _sse_label_hold_start = now
                else:
                    if _sse_label_hold_start is not None:
                        elapsed = now - _sse_label_hold_start
                        progress = min(elapsed / hold_duration, 1.0)
                        if elapsed >= hold_duration:
                            _sse_word += current_arabic
                            _sse_last_stable_label = None
                            _sse_label_hold_start = None
            else:
                _sse_letter = ""
                _sse_last_stable_label = None
                _sse_label_hold_start = None

                if _sse_last_hand_time is not None and (time.time() - _sse_last_hand_time) > space_timeout:
                    if _sse_word and not _sse_word.endswith(" "):
                        _sse_word += " "
                    _sse_last_hand_time = None

            _draw_landmarks(frame, landmarks)

            ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_b64 = base64.b64encode(buffer).decode("utf-8") if ret else ""

            data = {
                "frame": frame_b64,
                "letter": _sse_letter,
                "progress": round(progress, 4),
                "word": _sse_word,
            }

            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    except GeneratorExit:
        pass


def _draw_landmarks(frame: np.ndarray, landmarks: np.ndarray) -> None:
    """Draw hand landmarks on the frame using OpenCV."""
    if not np.any(landmarks != 0):
        return
    h, w = frame.shape[:2]
    pts = landmarks.reshape(21, 3)
    for i, (x, y, _) in enumerate(pts):
        cx, cy = int(x * w), int(y * h)
        cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
        cv2.circle(frame, (cx, cy), 7, (255, 0, 255), 1)
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]
    for i, j in connections:
        x1, y1 = int(pts[i][0] * w), int(pts[i][1] * h)
        x2, y2 = int(pts[j][0] * w), int(pts[j][1] * h)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)


@router.get("/arabic/sse-feed")
async def arabic_sse_feed(request: Request):
    """SSE streaming endpoint for Arabic real-time processing from server webcam."""
    return StreamingResponse(
        _generate_frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/arabic/check-camera")
def check_arabic_camera():
    """Check if the server webcam is accessible."""
    global _sse_cap
    if _sse_cap is not None and _sse_cap.isOpened():
        return {"status": "success", "message": "Camera is working"}
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        _sse_cap = cap
        return {"status": "success", "message": "Camera is working"}
    return {"status": "error", "message": "Could not open camera"}


@router.get("/arabic/get-word")
def get_arabic_word(current_user: CurrentUserDep):
    """Get the current confirmed word for the authenticated user."""
    if arabic_processor is None:
        raise HTTPException(status_code=503, detail="Arabic processor not available")
    return {"word": arabic_processor.get_word(current_user.id)}


@router.post("/arabic/speak-server")
def speak_arabic_word_server(current_user: CurrentUserDep):
    """Generate TTS audio and play it on the server speaker (Windows)."""
    if arabic_processor is None:
        raise HTTPException(status_code=503, detail="Arabic processor not available")

    word = arabic_processor.get_word(current_user.id)
    if not word.strip():
        raise HTTPException(status_code=400, detail="No word to speak")

    try:
        from gtts import gTTS

        temp_path = f"temp_arabic_{current_user.id}.mp3"
        tts = gTTS(text=word.strip(), lang="ar")
        tts.save(temp_path)

        try:
            import winsound
            winsound.PlaySound(temp_path, winsound.SND_FILENAME)
        except Exception as play_err:
            print(f"[WARN] winsound playback failed: {play_err}")
            import subprocess
            try:
                subprocess.run(
                    ["powershell", "-c",
                     f"(New-Object Media.SoundPlayer '{temp_path}').PlaySync()"],
                    capture_output=True, timeout=30,
                )
            except Exception as sub_err:
                print(f"[WARN] Fallback audio playback also failed: {sub_err}")

        os.remove(temp_path)
        return {"status": "success"}
    except Exception as e:
        print(f"[ERROR] TTS speak failed: {e}")
        raise HTTPException(status_code=500, detail=f"TTS failed: {e}")
