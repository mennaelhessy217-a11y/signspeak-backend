import os
from dotenv import load_dotenv

# Load environment variables BEFORE any project imports so that
# module-level os.getenv() calls in core/security.py, core/database.py, etc.
# pick up the values from .env
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from routers.translation import router as translation_router
from routers.auth import router as auth_router
from routers.history import router as history_router
from routers.settings import router as settings_router

app = FastAPI(title="SignSpeak API")

# Serve uploaded files (profile images, etc.)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ هنا الحل النهائي: ثبتنا الـ prefix لملف الـ auth
app.include_router(auth_router, prefix="/auth") 
app.include_router(translation_router, prefix="/translate", tags=["Translation"])
app.include_router(history_router, prefix="/history", tags=["History"])
app.include_router(settings_router)

@app.on_event("startup")
async def startup_event():
    print(f"[OK] SignSpeak Backend Started!")
    # Verify critical env vars are set (but don't print them)
    if not os.getenv("SECRET_KEY") or os.getenv("SECRET_KEY") == "change-me-to-a-random-secret-key":
        print("[WARN] SECRET_KEY is not set or is using the default value. Generate a strong key for production!")

@app.get("/")
async def root():
    return {
        "message": "SignSpeak Backend is Running", 
        "status": "ready",
    }