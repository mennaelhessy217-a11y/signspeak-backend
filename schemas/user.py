from datetime import datetime
from typing import Optional

from pydantic import BaseModel

class UserBase(BaseModel):
    username: str
    email: str

class UserCreate(UserBase):
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(UserBase):
    id: int
    profile_image: Optional[str] = None
    is_active: bool
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True

class UserVerify(BaseModel):
    email: str
    code: str

class UserUpdate(BaseModel):
    username: str | None = None
    email: str | None = None
    profile_image: str | None = None

class ForgotPasswordRequest(BaseModel):
    email: str

class ResetPasswordRequest(BaseModel):
    email: str
    code: str
    new_password: str

class GoogleAuth(BaseModel):
    id_token: str
