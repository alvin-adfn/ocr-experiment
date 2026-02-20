import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase


def utcnow():
    return datetime.now(timezone.utc)


def new_uuid():
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Agent(Base):
    __tablename__ = "agents"

    agent_id = Column(String, primary_key=True, default=new_uuid)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=False)
    llm_model = Column(String(255), nullable=False, default="gpt-4o-mini")
    system_prompt = Column(Text, nullable=False)
    is_core = Column(Boolean, nullable=False, default=False)
    is_active = Column(Boolean, nullable=False, default=True)
    rag_top_k = Column(Integer, nullable=False, default=5)
    confidence_weight = Column(Float, nullable=False, default=1.0)
    temperature = Column(Float, nullable=False, default=0.3)
    max_tokens = Column(Integer, nullable=False, default=1024)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Session(Base):
    __tablename__ = "sessions"

    session_id = Column(String, primary_key=True, default=new_uuid)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Message(Base):
    __tablename__ = "messages"

    message_id = Column(String, primary_key=True, default=new_uuid)
    session_id = Column(String, nullable=False, index=True)
    role = Column(String(20), nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    agents_used = Column(Text, default="")  # comma-separated agent_ids
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Document(Base):
    __tablename__ = "documents"

    document_id = Column(String, primary_key=True, default=new_uuid)
    agent_id = Column(String, nullable=False, index=True)
    name = Column(String(500), nullable=False)
    source_type = Column(String(50), nullable=False, default="text")
    chunk_count = Column(Integer, nullable=False, default=0)
    status = Column(String(20), nullable=False, default="active")
    content_preview = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), default=utcnow)


class Escalation(Base):
    __tablename__ = "escalations"

    escalation_id = Column(String, primary_key=True, default=new_uuid)
    session_id = Column(String, nullable=True)
    query = Column(Text, nullable=False)
    reason = Column(String(100), nullable=False, default="no_agent_match")
    status = Column(String(20), nullable=False, default="open")
    resolution_notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    resolved_at = Column(DateTime(timezone=True), nullable=True)
