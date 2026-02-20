import uuid

import tiktoken
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.vector_store import vector_store
from app.database import get_db
from app.llm import openai_provider
from app.models import Agent, Document

router = APIRouter(prefix="/v1/admin/documents", tags=["documents"])


class DocumentCreate(BaseModel):
    agent_id: str = Field(..., description="Agent this document belongs to")
    name: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1, description="Raw text content")
    chunk_size: int = Field(512, ge=50, le=2000, description="Tokens per chunk")
    chunk_overlap: int = Field(64, ge=0, le=500, description="Token overlap")


class DocumentOut(BaseModel):
    document_id: str
    agent_id: str
    name: str
    source_type: str
    chunk_count: int
    status: str
    created_at: str


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    agent_id: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Document).where(Document.status == "active")
    if agent_id:
        stmt = stmt.where(Document.agent_id == agent_id)
    result = await db.execute(stmt.order_by(Document.created_at.desc()))
    return [
        DocumentOut(
            document_id=d.document_id,
            agent_id=d.agent_id,
            name=d.name,
            source_type=d.source_type,
            chunk_count=d.chunk_count,
            status=d.status,
            created_at=str(d.created_at),
        )
        for d in result.scalars().all()
    ]


@router.post("", response_model=DocumentOut, status_code=201)
async def ingest_document(
    body: DocumentCreate,
    db: AsyncSession = Depends(get_db),
):
    # Verify agent exists
    result = await db.execute(
        select(Agent).where(Agent.agent_id == body.agent_id)
    )
    agent = result.scalar_one_or_none()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    # Chunk the content
    chunks = _chunk_text(body.content, body.chunk_size, body.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=422, detail="No chunks produced from content")

    document_id = str(uuid.uuid4())

    # Embed all chunks
    embeddings = await openai_provider.embed_batch(chunks)

    # Store in vector store
    kb = vector_store.get_collection("knowledge_base")
    for i, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
        kb.add(
            id=f"{document_id}_{i}",
            embedding=embedding,
            metadata={
                "agent_id": body.agent_id,
                "document_id": document_id,
                "chunk_index": i,
                "text": chunk_text,
            },
        )

    # Save to DB
    doc = Document(
        document_id=document_id,
        agent_id=body.agent_id,
        name=body.name,
        source_type="text",
        chunk_count=len(chunks),
        content_preview=body.content[:500],
    )
    db.add(doc)
    await db.commit()

    return DocumentOut(
        document_id=doc.document_id,
        agent_id=doc.agent_id,
        name=doc.name,
        source_type=doc.source_type,
        chunk_count=doc.chunk_count,
        status=doc.status,
        created_at=str(doc.created_at),
    )


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document).where(Document.document_id == document_id)
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove chunks from vector store
    kb = vector_store.get_collection("knowledge_base")
    kb.remove_by_metadata("document_id", document_id)

    # Soft delete
    doc.status = "deleted"
    await db.commit()


def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into token-based chunks with overlap."""
    try:
        enc = tiktoken.encoding_for_model("gpt-4o-mini")
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")

    tokens = enc.encode(text)
    if not tokens:
        return []

    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text)
        start += chunk_size - overlap
        if start >= len(tokens):
            break

    return chunks
