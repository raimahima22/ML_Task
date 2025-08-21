# app/api/booking.py
from fastapi import APIRouter, BackgroundTasks, HTTPException
from app.models.schemas import BookingRequest, BookingResponse
from uuid import uuid4
from app.core.emailer import send_email_async
from app.core.db import AsyncSessionLocal
from app.models.orm_models import Booking
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()

@router.post("/", response_model=BookingResponse)
async def book_interview(payload: BookingRequest, background_tasks: BackgroundTasks):
    booking_id = uuid4().hex
    # basic validation could be extended
    if payload.date < datetime.utcnow():
        raise HTTPException(status_code=400, detail="Booking date must be in future")

    # store in SQL
    async with AsyncSessionLocal() as session:  # type: AsyncSession
        b = Booking(
            id=booking_id,
            name=payload.name,
            email=payload.email,
            start_time=payload.date,
            duration_minutes=payload.duration_minutes,
            notes=payload.notes,
        )
        session.add(b)
        await session.commit()

    # send confirmation email in background
    subject = f"Interview confirmed — {payload.date.isoformat()}"
    body = f"Hello {payload.name},\n\nYour interview has been scheduled on {payload.date.isoformat()}.\n\nRegards"
    background_tasks.add_task(send_email_async, payload.email, subject, body)

    return BookingResponse(booking_id=booking_id, status="confirmed")
