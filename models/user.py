from sqlalchemy import Column, Integer, String, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from core.database import Base 

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    google_id = Column(String, nullable=True, unique=True)
    hashed_password = Column(String, nullable=True)
    
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    profile_image = Column(String, nullable=True)
    is_active = Column(Boolean, default=False)
    verification_code = Column(String, nullable=True)
    verification_code_expires_at = Column(DateTime, nullable=True)

    # إضافة cascade="all, delete" عشان لو مسحت يوزر، إعداداته وسجله يتمسحوا معاه
    settings = relationship("UserSettings", back_populates="user", uselist=False, cascade="all, delete")
    history = relationship("TranslationHistory", back_populates="user", cascade="all, delete")

class UserSettings(Base):
    __tablename__ = "user_settings"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    language = Column(String, default="ar")
    sign_type = Column(String, default="Egyptian")
    vibration_enabled = Column(Boolean, default=True)
    sound_enabled = Column(Boolean, default=False)
    colorblind_mode = Column(Boolean, default=False)
    high_contrast_mode = Column(Boolean, default=False)
    camera_enabled = Column(Boolean, default=True)
    mic_enabled = Column(Boolean, default=False)
    notifications_enabled = Column(Boolean, default=True)

    user = relationship("User", back_populates="settings")

class TranslationHistory(Base):
    __tablename__ = "translation_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"))
    
    # تعديل: تسجيل مسار الفيديو اللي اليوزر رفعه (مهم للـ Debugging)
    video_path = Column(String, nullable=True) 
    translated_text = Column(String, nullable=False)
    
    # استخدام timezone-aware datetime
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="history")