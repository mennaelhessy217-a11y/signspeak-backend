from typing import Annotated, List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from core.database import get_db
from core.dependencies import get_current_user
from models.user import User, TranslationHistory
from schemas.history import TranslationHistoryResponse

router = APIRouter()

DbDep = Annotated[Session, Depends(get_db)]
CurrentUserDep = Annotated[User, Depends(get_current_user)]

@router.get("/", response_model=List[TranslationHistoryResponse])
def get_history(
    current_user: CurrentUserDep,
    db: DbDep
):
    """Get all translation history for the authenticated user (newest first)."""
    records = (
        db.query(TranslationHistory)
        .filter(TranslationHistory.user_id == current_user.id)
        .order_by(TranslationHistory.created_at.desc())
        .all()
    )
    return records

@router.delete("/{record_id}")
def delete_history_record(
    record_id: int,
    current_user: CurrentUserDep,
    db: DbDep
):
    """Delete a specific history entry owned by the authenticated user."""
    record = (
        db.query(TranslationHistory)
        .filter(
            TranslationHistory.id == record_id,
            TranslationHistory.user_id == current_user.id
        )
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Record not found")

    db.delete(record)
    db.commit()
    return {"message": "Record deleted successfully"}

@router.delete("/clear/all")
def clear_history(
    current_user: CurrentUserDep,
    db: DbDep
):
    """Delete all translation history for the authenticated user."""
    deleted_count = (
        db.query(TranslationHistory)
        .filter(TranslationHistory.user_id == current_user.id)
        .delete()
    )
    db.commit()
    return {"message": f"Cleared {deleted_count} record(s)"}