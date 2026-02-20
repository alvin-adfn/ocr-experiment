import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select

from app.api.admin.agents import router as agents_router
from app.api.admin.documents import router as documents_router
from app.api.query import router as query_router
from app.api.sessions import router as sessions_router
from app.config import settings
from app.core.vector_store import vector_store
from app.database import async_session, engine
from app.llm import openai_provider
from app.models import Agent, Base

logger = logging.getLogger("uvicorn.error")


async def _seed_personas():
    """Load seed personas from JSON if the agents table is empty."""
    seed_path = Path(__file__).parent.parent / "seed_data" / "personas.json"
    if not seed_path.exists():
        logger.info("No seed data file found, skipping seed.")
        return

    async with async_session() as db:
        result = await db.execute(select(Agent))
        existing = result.scalars().all()
        if existing:
            logger.info(f"Found {len(existing)} existing agents, skipping seed.")
            # Still rebuild vector store from existing agents
            for agent in existing:
                if agent.is_active:
                    embedding = await openai_provider.embed(agent.description)
                    vector_store.get_collection("agent_capabilities").add(
                        id=agent.agent_id,
                        embedding=embedding,
                        metadata={
                            "agent_id": agent.agent_id,
                            "name": agent.name,
                            "is_active": True,
                        },
                    )
            logger.info("Rebuilt agent capability vectors from DB.")
            return

        with open(seed_path) as f:
            personas = json.load(f)

        for persona in personas:
            seed_knowledge = persona.pop("seed_knowledge", [])

            agent = Agent(
                name=persona["name"],
                description=persona["description"],
                system_prompt=persona["system_prompt"],
                llm_model=persona.get("llm_model", "gpt-4o-mini"),
                rag_top_k=persona.get("rag_top_k", 5),
                temperature=persona.get("temperature", 0.3),
                max_tokens=persona.get("max_tokens", 1024),
                is_core=persona.get("is_core", False),
                is_active=True,
            )
            db.add(agent)
            await db.flush()

            # Embed capability description
            desc_embedding = await openai_provider.embed(agent.description)
            vector_store.get_collection("agent_capabilities").add(
                id=agent.agent_id,
                embedding=desc_embedding,
                metadata={
                    "agent_id": agent.agent_id,
                    "name": agent.name,
                    "is_active": True,
                },
            )
            logger.info(f"Seeded persona: {agent.name} ({agent.agent_id})")

            # Ingest seed knowledge chunks
            if seed_knowledge:
                embeddings = await openai_provider.embed_batch(seed_knowledge)
                kb = vector_store.get_collection("knowledge_base")
                for i, (text, emb) in enumerate(zip(seed_knowledge, embeddings)):
                    kb.add(
                        id=f"seed_{agent.agent_id}_{i}",
                        embedding=emb,
                        metadata={
                            "agent_id": agent.agent_id,
                            "document_id": f"seed_{agent.agent_id}",
                            "chunk_index": i,
                            "text": text,
                        },
                    )
                logger.info(
                    f"  Ingested {len(seed_knowledge)} seed knowledge chunks "
                    f"for {agent.name}"
                )

        await db.commit()
        logger.info(f"Seed complete: {len(personas)} personas loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created.")

    await _seed_personas()
    logger.info("Startup complete.")

    yield

    # Shutdown
    await engine.dispose()


app = FastAPI(
    title="CB OCR Multi-Agent Prototype",
    description="Minimal prototype of the multi-agent persona research system",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Simple API key auth middleware ---
async def verify_api_key(request: Request):
    # Skip auth for health check and docs
    if request.url.path in ("/health", "/docs", "/openapi.json", "/redoc"):
        return
    api_key = request.headers.get("X-API-Key")
    if api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# Apply auth to all routes except health
app.include_router(query_router, dependencies=[Depends(verify_api_key)])
app.include_router(sessions_router, dependencies=[Depends(verify_api_key)])
app.include_router(agents_router, dependencies=[Depends(verify_api_key)])
app.include_router(documents_router, dependencies=[Depends(verify_api_key)])


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "agents_in_vector_store": len(
            vector_store.get_collection("agent_capabilities").entries
        ),
        "knowledge_chunks": len(
            vector_store.get_collection("knowledge_base").entries
        ),
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "detail": str(exc)},
    )
