from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Message, Session

router = APIRouter()


class MessageOut(BaseModel):
    role: str
    content: str
    agents_used: str | None = None
    created_at: str


class SessionResponse(BaseModel):
    session_id: str
    created_at: str
    messages: list[MessageOut]


@router.get("/v1/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Session).where(Session.session_id == session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
    )
    messages = result.scalars().all()

    return SessionResponse(
        session_id=session.session_id,
        created_at=str(session.created_at),
        messages=[
            MessageOut(
                role=m.role,
                content=m.content,
                agents_used=m.agents_used,
                created_at=str(m.created_at),
            )
            for m in messages
        ],
    )


@router.delete("/v1/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Session).where(Session.session_id == session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    await db.execute(
        delete(Message).where(Message.session_id == session_id)
    )
    await db.execute(
        delete(Session).where(Session.session_id == session_id)
    )
    await db.commit()
