from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class TranslationHistoryBase(BaseModel):
    input_text: Optional[str] = None
    translated_text: str

class TranslationHistoryCreate(TranslationHistoryBase):
    pass

class TranslationHistoryResponse(TranslationHistoryBase):
    id: int
    user_id: int
    created_at: datetime

    class Config:
        from_attributes = True
