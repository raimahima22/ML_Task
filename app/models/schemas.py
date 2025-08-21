# app/models/schemas.py
from pydantic import BaseModel, EmailStr
from typing import Optional, List
from datetime import datetime

class IngestResponse(BaseModel):
    doc_id: str
    num_chunks: int

class ChatRequest(BaseModel):
    chat_id: str
    message: str
    top_k: int = 5
    vector_db: str = "qdrant"  # or pinecone
    similarity: str = "cosine" # or dot

class ChatResponse(BaseModel):
    reply: str
    sources: List[dict]

class BookingRequest(BaseModel):
    name: str
    email: EmailStr
    date: datetime
    duration_minutes: Optional[int] = 30
    notes: Optional[str] = None

class BookingResponse(BaseModel):
    booking_id: str
    status: str
