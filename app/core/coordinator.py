"""
Coordinator: the central orchestrator.
1. Load session history
2. Embed query → semantic agent selection
3. Dispatch matched agents in parallel
4. Synthesise final response
5. Save messages
"""

import asyncio
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.agent_runner import run_agent
from app.core.vector_store import vector_store
from app.llm import openai_provider
from app.models import Agent, Escalation, Message, Session


async def process_query(
    db: AsyncSession,
    query: str,
    session_id: str | None = None,
    top_n_agents: int | None = None,
) -> dict:
    """
    Main query processing pipeline.
    """
    top_n = top_n_agents or settings.default_top_n_agents

    # --- 1. Resolve session ---
    if not session_id:
        session_id = str(uuid.uuid4())

    result = await db.execute(
        select(Session).where(Session.session_id == session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        session = Session(session_id=session_id)
        db.add(session)
        await db.flush()

    # --- 2. Load conversation history ---
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .limit(settings.message_history_window)
    )
    history_rows = list(reversed(result.scalars().all()))
    conversation_context = [
        {"role": msg.role, "content": msg.content} for msg in history_rows
    ]

    # --- 3. Semantic agent selection ---
    query_embedding = await openai_provider.embed(query)
    capabilities = vector_store.get_collection("agent_capabilities")
    matches = capabilities.search(
        query_embedding=query_embedding,
        top_k=top_n,
        threshold=settings.agent_similarity_threshold,
    )

    # Filter to only active agents
    matched_agent_ids = [m[0] for m in matches]
    if matched_agent_ids:
        result = await db.execute(
            select(Agent).where(
                Agent.agent_id.in_(matched_agent_ids),
                Agent.is_active == True,
            )
        )
        agents = result.scalars().all()
    else:
        agents = []

    # --- 4. Handle escalation (no agents matched) ---
    if not agents:
        escalation_id = str(uuid.uuid4())
        escalation = Escalation(
            escalation_id=escalation_id,
            session_id=session_id,
            query=query,
            reason="no_agent_match",
        )
        db.add(escalation)

        # Save user message
        db.add(
            Message(
                session_id=session_id,
                role="user",
                content=query,
            )
        )
        fallback = (
            "Your query has been escalated to our team and will be "
            "addressed shortly."
        )
        db.add(
            Message(
                session_id=session_id,
                role="assistant",
                content=fallback,
            )
        )
        await db.commit()

        return {
            "session_id": session_id,
            "response": fallback,
            "agents_used": [],
            "escalated": True,
            "escalation_id": escalation_id,
            "partial": False,
        }

    # --- 5. Dispatch agents in parallel ---
    tasks = []
    for agent in agents:
        tasks.append(
            run_agent(
                agent_id=agent.agent_id,
                agent_name=agent.name,
                system_prompt=agent.system_prompt,
                query=query,
                conversation_context=conversation_context,
                rag_top_k=agent.rag_top_k,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                model=agent.llm_model,
            )
        )

    agent_results = await asyncio.gather(*tasks)

    # --- 6. Check results ---
    successful = [r for r in agent_results if r["success"]]
    partial = len(successful) < len(agent_results)

    if not successful:
        return {
            "session_id": session_id,
            "response": "All agents failed to process the query.",
            "agents_used": [],
            "escalated": False,
            "escalation_id": None,
            "partial": True,
            "error": "all_agents_failed",
        }

    # --- 7. Synthesise ---
    if len(successful) == 1:
        final_response = successful[0]["response"]
    else:
        final_response = await _synthesise(query, successful, conversation_context)

    agents_used = [r["agent_id"] for r in successful]

    # --- 8. Save messages ---
    db.add(
        Message(
            session_id=session_id,
            role="user",
            content=query,
        )
    )
    db.add(
        Message(
            session_id=session_id,
            role="assistant",
            content=final_response,
            agents_used=",".join(agents_used),
        )
    )
    await db.commit()

    return {
        "session_id": session_id,
        "response": final_response,
        "agents_used": agents_used,
        "escalated": False,
        "escalation_id": None,
        "partial": partial,
    }


async def _synthesise(
    query: str,
    agent_results: list[dict],
    conversation_context: list[dict],
) -> str:
    """Synthesise multiple agent outputs into a single coherent response."""
    agent_outputs = "\n\n".join(
        f"--- {r['agent_name']} ---\n{r['response']}" for r in agent_results
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a synthesis coordinator. Multiple AI personas have provided "
                "their perspectives on a research query. Your job is to combine their "
                "outputs into a single, coherent, well-structured response.\n\n"
                "Guidelines:\n"
                "- Integrate all perspectives naturally\n"
                "- Attribute viewpoints to the persona role where relevant "
                "(e.g. 'From a CEO perspective...')\n"
                "- Resolve any contradictions by presenting both views\n"
                "- Maintain the professional, research-grounded tone\n"
                "- Do not invent information beyond what the personas provided"
            ),
        },
    ]
    messages.extend(conversation_context[-4:])  # Last 2 turns for context
    messages.append(
        {
            "role": "user",
            "content": (
                f"Original query: {query}\n\n"
                f"Persona responses:\n\n{agent_outputs}\n\n"
                "Please synthesise these into a single coherent response."
            ),
        }
    )

    return await openai_provider.chat(
        messages=messages,
        temperature=0.3,
        max_tokens=1500,
    )
