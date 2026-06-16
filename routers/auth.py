import os
import shutil
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from datetime import datetime, timedelta, timezone
import random
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

from core.database import get_db
from models.user import User
from schemas.user import (
    UserCreate,
    UserResponse,
    UserUpdate,
    UserVerify,
    ForgotPasswordRequest,
    ResetPasswordRequest,
    GoogleAuth,
)
from core.security import get_password_hash, verify_password, create_access_token, ACCESS_TOKEN_EXPIRE_MINUTES, GOOGLE_CLIENT_ID
from core.dependencies import get_current_user
from core.email import send_otp_email

router = APIRouter(tags=["Authentication"])

DbDep = Annotated[Session, Depends(get_db)]



@router.post("/register", response_model=UserResponse)
def register(user: UserCreate, db: DbDep):
    db_user = db.query(User).filter((User.username == user.username) | (User.email == user.email)).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username or email already registered")
    
    hashed_password = get_password_hash(user.password)
    
    # 1. توليد كود عشوائي من 4 أرقام
    otp_code = str(random.randint(1000, 9999))
    # 2. تحديد وقت انتهاء الكود (مثلاً 15 دقيقة)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=15)
    
    new_user = User(
        username=user.username,
        email=user.email,
        hashed_password=hashed_password,
        is_active=False,  # رجعناها False عشان لازم يتفعل الأول
        verification_code=otp_code,
        verification_code_expires_at=expires_at
    )
    
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    # 3. إرسال الكود عبر البريد الإلكتروني
    send_otp_email(new_user.email, otp_code)
    
    return new_user

@router.post("/verify")
def verify_account(data: UserVerify, db: DbDep):
    """مسار التحقق من الكود وتفعيل الحساب"""
    user = db.query(User).filter(User.email == data.email).first()
    
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    if user.is_active:
        return {"message": "Account is already active"}
    
    # التأكد من صحة الكود
    if not user.verification_code or user.verification_code != data.code:
        raise HTTPException(status_code=400, detail="Invalid verification code")
    
    # التأكد من عدم انتهاء صلاحية الكود
    now = datetime.now(timezone.utc)
    if user.verification_code_expires_at.replace(tzinfo=timezone.utc) < now:
        raise HTTPException(status_code=400, detail="Verification code has expired")
    
    # ✅ تفعيل الحساب ومسح الكود
    user.is_active = True
    user.verification_code = None
    user.verification_code_expires_at = None
    db.commit()
    
    return {"message": "Account verified successfully! You can login now."}

@router.post("/login")
def login(
    db: DbDep,
    form_data: OAuth2PasswordRequestForm = Depends(), 
):
    db_user = db.query(User).filter(User.username == form_data.username).first()
    
    if not db_user or not db_user.hashed_password or not verify_password(form_data.password, db_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # هنا القفل: لو مش متفعل مش هيدخل
    if not db_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, 
            detail="Account is inactive. Please verify your email first using the OTP sent."
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": db_user.username}, expires_delta=access_token_expires
    )
    
    return {"access_token": access_token, "token_type": "bearer"}

@router.post("/google")
def google_auth(data: GoogleAuth, db: DbDep):
    try:
        request = google_requests.Request()
        id_info = id_token.verify_oauth2_token(data.id_token, request, GOOGLE_CLIENT_ID)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")

    google_id = id_info["sub"]
    email = id_info.get("email", "")
    name = id_info.get("name", email.split("@")[0])

    user = db.query(User).filter(
        (User.google_id == google_id) | (User.email == email)
    ).first()

    if user:
        if not user.google_id:
            user.google_id = google_id
            db.commit()
    else:
        username = name.replace(" ", "_").lower()
        base_username = username
        counter = 1
        while db.query(User).filter(User.username == username).first():
            username = f"{base_username}{counter}"
            counter += 1

        user = User(
            username=username,
            email=email,
            google_id=google_id,
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer", "username": user.username}

CurrentUserDep = Annotated[User, Depends(get_current_user)]

UPLOAD_DIR = "uploads/profiles"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.get("/me", response_model=UserResponse)
def get_me(current_user: CurrentUserDep):
    return current_user


@router.post("/me/profile-image")
def upload_profile_image(
    file: UploadFile = File(...),
    current_user: CurrentUserDep = None,
    db: DbDep = None,
):
    """Upload or update profile image"""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Delete old image if exists
    if current_user.profile_image:
        old_path = os.path.join(UPLOAD_DIR, current_user.profile_image)
        if os.path.exists(old_path):
            os.remove(old_path)

    # Save new image with unique name
    ext = os.path.splitext(file.filename or "image.jpg")[1]
    filename = f"user_{current_user.id}_{int(datetime.now(timezone.utc).timestamp())}{ext}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    current_user.profile_image = filename
    db.commit()
    db.refresh(current_user)

    return {"profile_image": filename}


@router.delete("/me/profile-image")
def delete_profile_image(
    current_user: CurrentUserDep = None,
    db: DbDep = None,
):
    """Remove profile image"""
    if current_user.profile_image:
        old_path = os.path.join(UPLOAD_DIR, current_user.profile_image)
        if os.path.exists(old_path):
            os.remove(old_path)
        current_user.profile_image = None
        db.commit()

    return {"message": "Profile image removed"}

@router.put("/me", response_model=UserResponse)
def update_profile(updates: UserUpdate, current_user: CurrentUserDep, db: DbDep):
    if updates.username is not None:
        existing = db.query(User).filter(User.username == updates.username).first()
        if existing and existing.id != current_user.id:
            raise HTTPException(status_code=400, detail="Username already taken")
        current_user.username = updates.username
    
    if updates.email is not None:
        existing = db.query(User).filter(User.email == updates.email).first()
        if existing and existing.id != current_user.id:
            raise HTTPException(status_code=400, detail="Email already registered")
        current_user.email = updates.email
    
    db.commit()
    db.refresh(current_user)
    return current_user

@router.put("/change-password")
def change_password(
    data: dict,
    current_user: CurrentUserDep,
    db: DbDep,
):
    current_password = data.get("current_password")
    new_password = data.get("new_password")
    
    if not current_password or not new_password:
        raise HTTPException(status_code=400, detail="Both current and new password are required")
    
    if len(new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters")
    
    if not current_user.hashed_password:
        raise HTTPException(status_code=400, detail="Cannot change password for Google-authenticated accounts")
    
    if not verify_password(current_password, current_user.hashed_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    
    if current_password == new_password:
        raise HTTPException(status_code=400, detail="New password must be different from current password")
    
    current_user.hashed_password = get_password_hash(new_password)
    db.commit()
    return {"message": "Password updated successfully"}

@router.post("/forgot-password")
def forgot_password(data: ForgotPasswordRequest, db: DbDep):
    """Request a password reset code via email"""
    user = db.query(User).filter(User.email == data.email).first()
    if not user:
        # Don't reveal whether the email exists
        print(f"[FORGOT-PASSWORD] No account found for {data.email}")
        return {"message": "If an account with that email exists, a verification code has been sent."}

    # Generate 4-digit OTP
    otp_code = str(random.randint(1000, 9999))
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=15)

    user.verification_code = otp_code
    user.verification_code_expires_at = expires_at
    db.commit()

    send_otp_email(user.email, otp_code)

    return {"message": "If an account with that email exists, a verification code has been sent."}


@router.post("/reset-password")
def reset_password(data: ResetPasswordRequest, db: DbDep):
    """Reset password using the verification code sent via email"""
    user = db.query(User).filter(User.email == data.email).first()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Verify code
    if not user.verification_code or user.verification_code != data.code:
        raise HTTPException(status_code=400, detail="Invalid verification code")

    # Check expiration
    now = datetime.now(timezone.utc)
    if user.verification_code_expires_at.replace(tzinfo=timezone.utc) < now:
        raise HTTPException(status_code=400, detail="Verification code has expired")

    # Update password and clear code
    if len(data.new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters")

    user.hashed_password = get_password_hash(data.new_password)
    user.verification_code = None
    user.verification_code_expires_at = None
    db.commit()

    return {"message": "Password reset successfully"}


@router.delete("/me")
def delete_account(current_user: CurrentUserDep, db: DbDep):
    db.delete(current_user)
    db.commit()
    return {"message": "Account deleted successfully"}