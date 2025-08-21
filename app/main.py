# app/main.py
from fastapi import FastAPI
from app.api import ingest, chat, booking
import logging
from dotenv import load_dotenv
import os
import openai

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

app = FastAPI(title="RAG Backend", version="1.0")

app.include_router(ingest.router, prefix="/api/ingest", tags=["ingest"])
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(booking.router, prefix="/api/booking", tags=["booking"])

@app.get("/health")
async def health():
    return {"status": "ok"}
