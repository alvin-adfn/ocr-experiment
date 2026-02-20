"""
Single agent execution: RAG retrieval + LLM call.
Stateless — receives everything it needs from the coordinator.
"""

from app.config import settings
from app.core.vector_store import vector_store
from app.llm import openai_provider


async def run_agent(
    agent_id: str,
    agent_name: str,
    system_prompt: str,
    query: str,
    conversation_context: list[dict],
    rag_top_k: int = 5,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: str | None = None,
) -> dict:
    """
    Execute a single agent:
    1. Embed the query
    2. RAG: search knowledge_base filtered by agent_id
    3. Build prompt with system_prompt + chunks + context + query
    4. Call LLM
    5. Return structured result
    """
    try:
        # 1. Embed query for RAG
        query_embedding = await openai_provider.embed(query)

        # 2. RAG retrieval
        kb = vector_store.get_collection("knowledge_base")
        rag_results = kb.search(
            query_embedding=query_embedding,
            top_k=rag_top_k,
            threshold=0.3,
            filter_key="agent_id",
            filter_value=agent_id,
        )

        # 3. Build context from retrieved chunks
        rag_context = ""
        if rag_results:
            chunks = []
            for _, score, metadata in rag_results:
                text = metadata.get("text", "")
                if text:
                    chunks.append(f"[Relevance: {score:.2f}] {text}")
            rag_context = "\n\n---\n\n".join(chunks)

        # 4. Build messages
        messages = [{"role": "system", "content": system_prompt}]

        if rag_context:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "The following research context has been retrieved from the "
                        "knowledge base. Use it to ground your response. Only assert "
                        "facts that are supported by this context. If the context does "
                        "not cover the question, express uncertainty in character.\n\n"
                        f"{rag_context}"
                    ),
                }
            )

        # Add conversation history
        messages.extend(conversation_context)

        # Add the current query
        messages.append({"role": "user", "content": query})

        # 5. Call LLM
        response = await openai_provider.chat(
            messages=messages,
            model=model or settings.chat_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return {
            "agent_id": agent_id,
            "agent_name": agent_name,
            "response": response,
            "chunks_used": len(rag_results),
            "success": True,
        }

    except Exception as e:
        return {
            "agent_id": agent_id,
            "agent_name": agent_name,
            "response": "",
            "chunks_used": 0,
            "success": False,
            "error": str(e),
        }
