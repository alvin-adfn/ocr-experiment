from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.vector_store import vector_store
from app.database import get_db
from app.llm import openai_provider
from app.models import Agent

router = APIRouter(prefix="/v1/admin/agents", tags=["agents"])


class AgentCreate(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    system_prompt: str = Field(..., min_length=1)
    llm_model: str = "gpt-4o-mini"
    rag_top_k: int = 5
    confidence_weight: float = 1.0
    temperature: float = 0.3
    max_tokens: int = 1024
    is_active: bool = True


class AgentUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    system_prompt: str | None = None
    llm_model: str | None = None
    rag_top_k: int | None = None
    confidence_weight: float | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    is_active: bool | None = None


class AgentOut(BaseModel):
    agent_id: str
    name: str
    description: str
    llm_model: str
    is_core: bool
    is_active: bool
    rag_top_k: int
    confidence_weight: float
    temperature: float
    max_tokens: int
    created_at: str
    updated_at: str


def _agent_to_out(agent: Agent) -> AgentOut:
    return AgentOut(
        agent_id=agent.agent_id,
        name=agent.name,
        description=agent.description,
        llm_model=agent.llm_model,
        is_core=agent.is_core,
        is_active=agent.is_active,
        rag_top_k=agent.rag_top_k,
        confidence_weight=agent.confidence_weight,
        temperature=agent.temperature,
        max_tokens=agent.max_tokens,
        created_at=str(agent.created_at),
        updated_at=str(agent.updated_at),
    )


@router.get("", response_model=list[AgentOut])
async def list_agents(
    is_active: bool | None = None,
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Agent)
    if is_active is not None:
        stmt = stmt.where(Agent.is_active == is_active)
    result = await db.execute(stmt.order_by(Agent.created_at.asc()))
    return [_agent_to_out(a) for a in result.scalars().all()]


@router.get("/{agent_id}", response_model=AgentOut)
async def get_agent(agent_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Agent).where(Agent.agent_id == agent_id)
    )
    agent = result.scalar_one_or_none()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return _agent_to_out(agent)


@router.post("", response_model=AgentOut, status_code=201)
async def create_agent(
    body: AgentCreate,
    db: AsyncSession = Depends(get_db),
):
    agent = Agent(
        name=body.name,
        description=body.description,
        system_prompt=body.system_prompt,
        llm_model=body.llm_model,
        rag_top_k=body.rag_top_k,
        confidence_weight=body.confidence_weight,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        is_active=body.is_active,
        is_core=False,
    )
    db.add(agent)
    await db.flush()

    # Embed capability description and add to vector store
    embedding = await openai_provider.embed(agent.description)
    capabilities = vector_store.get_collection("agent_capabilities")
    capabilities.add(
        id=agent.agent_id,
        embedding=embedding,
        metadata={"agent_id": agent.agent_id, "name": agent.name, "is_active": True},
    )

    await db.commit()
    return _agent_to_out(agent)


@router.put("/{agent_id}", response_model=AgentOut)
async def update_agent(
    agent_id: str,
    body: AgentUpdate,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Agent).where(Agent.agent_id == agent_id)
    )
    agent = result.scalar_one_or_none()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    update_data = body.model_dump(exclude_unset=True)
    description_changed = False

    for key, value in update_data.items():
        if key == "description" and value != agent.description:
            description_changed = True
        setattr(agent, key, value)

    # Re-embed if description changed
    if description_changed:
        embedding = await openai_provider.embed(agent.description)
        capabilities = vector_store.get_collection("agent_capabilities")
        capabilities.add(
            id=agent.agent_id,
            embedding=embedding,
            metadata={
                "agent_id": agent.agent_id,
                "name": agent.name,
                "is_active": agent.is_active,
            },
        )

    await db.commit()
    await db.refresh(agent)
    return _agent_to_out(agent)


@router.delete("/{agent_id}", status_code=204)
async def deactivate_agent(
    agent_id: str,
    hard: bool = False,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Agent).where(Agent.agent_id == agent_id)
    )
    agent = result.scalar_one_or_none()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    if hard:
        await db.delete(agent)
        vector_store.get_collection("agent_capabilities").remove(agent_id)
    else:
        agent.is_active = False

    await db.commit()


@router.post("/{agent_id}/activate", response_model=AgentOut)
async def activate_agent(agent_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Agent).where(Agent.agent_id == agent_id)
    )
    agent = result.scalar_one_or_none()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent.is_active = True
    await db.commit()
    await db.refresh(agent)
    return _agent_to_out(agent)
