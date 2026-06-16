from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from models.user import User, UserSettings
from schemas.settings import UserSettingsUpdate, UserSettingsResponse
from core.database import get_db
from core.dependencies import get_current_user

router = APIRouter(prefix="/settings", tags=["settings"])

DbDep = Annotated[Session, Depends(get_db)]
CurrentUserDep = Annotated[User, Depends(get_current_user)]

@router.get("/", response_model=UserSettingsResponse)
def get_settings(current_user: CurrentUserDep, db: DbDep):
    if not current_user.settings:
        # Create default settings if none exist
        new_settings = UserSettings(user_id=current_user.id)
        db.add(new_settings)
        db.commit()
        db.refresh(new_settings)
        return new_settings
    return current_user.settings

@router.put("/", response_model=UserSettingsResponse)
def update_settings(settings: UserSettingsUpdate, current_user: CurrentUserDep, db: DbDep):
    if not current_user.settings:
        new_settings = UserSettings(user_id=current_user.id, **settings.model_dump(exclude_unset=True))
        db.add(new_settings)
        db.commit()
        db.refresh(new_settings)
        return new_settings
    
    for key, value in settings.model_dump(exclude_unset=True).items():
        setattr(current_user.settings, key, value)
    
    db.commit()
    db.refresh(current_user.settings)
    return current_user.settings
