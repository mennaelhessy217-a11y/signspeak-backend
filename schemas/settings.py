from pydantic import BaseModel
from typing import Optional

class UserSettingsBase(BaseModel):
    language: Optional[str] = "ar"
    sign_type: Optional[str] = "Egyptian"
    vibration_enabled: Optional[bool] = True
    sound_enabled: Optional[bool] = False
    colorblind_mode: Optional[bool] = False
    high_contrast_mode: Optional[bool] = False
    camera_enabled: Optional[bool] = True
    mic_enabled: Optional[bool] = False
    notifications_enabled: Optional[bool] = True

class UserSettingsUpdate(UserSettingsBase):
    pass

class UserSettingsResponse(UserSettingsBase):
    id: int
    user_id: int

    class Config:
        from_attributes = True
