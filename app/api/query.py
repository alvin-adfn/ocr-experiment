from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.coordinator import process_query
from app.database import get_db

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The research question")
    session_id: str | None = Field(None, description="Session ID (from n8n)")
    top_n_agents: int | None = Field(None, ge=1, le=10, description="Max agents")


class QueryResponse(BaseModel):
    session_id: str
    response: str
    agents_used: list[str]
    escalated: bool
    escalation_id: str | None = None
    partial: bool = False


@router.post("/v1/query", response_model=QueryResponse)
async def query(request: QueryRequest, db: AsyncSession = Depends(get_db)):
    result = await process_query(
        db=db,
        query=request.query,
        session_id=request.session_id,
        top_n_agents=request.top_n_agents,
    )
    return QueryResponse(**result)
