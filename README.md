# CB OCR Multi-Agent Prototype

Minimal prototype of the multi-agent persona research system. Uses SQLite + in-memory vectors instead of PostgreSQL + Qdrant. Designed for local experimentation.

## Quick Start

```bash
cd cb-ocr-prototype
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

cp .env.example .env
# Edit .env — add your OPENAI_API_KEY

uvicorn app.main:app --reload
```

On first startup, the app seeds 2 personas (MAT CEO + Director of Education) with sample knowledge.

## Test It

```bash
# Health check
curl http://localhost:8000/health

# Query (sync)
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-test-key-123" \
  -d '{"query": "What are MAT CEOs most concerned about regarding budgets?", "session_id": "test-1"}'

# Follow-up (same session)
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-test-key-123" \
  -d '{"query": "How does that compare to what Directors of Education think?", "session_id": "test-1"}'

# List agents
curl http://localhost:8000/v1/admin/agents \
  -H "X-API-Key: dev-test-key-123"

# Ingest a document
curl -X POST http://localhost:8000/v1/admin/documents \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-test-key-123" \
  -d '{"agent_id": "<AGENT_ID>", "name": "Test Report", "content": "Your research text here..."}'
```

## API Docs

Once running, visit http://localhost:8000/docs for the interactive Swagger UI.

## Connecting to n8n

1. Expose the local server: `ngrok http 8000`
2. In n8n, create a workflow: MS Teams Trigger → HTTP Request node
3. Point the HTTP Request to your ngrok URL + `/v1/query`
4. Set the `X-API-Key` header to your API key
5. Map Teams message content to the `query` field

## Architecture

```
MS Teams → n8n → FastAPI API
                    ↓
              Coordinator
              ↓         ↓
          Agent A    Agent B    (parallel)
          ↓    ↓     ↓    ↓
         RAG  LLM   RAG  LLM
              ↓
          Synthesis
              ↓
           Response
```

## What's NOT included (prototype scope)

- Docker / PostgreSQL / Qdrant (using SQLite + numpy instead)
- Streaming / async response modes
- Datadog / LangSmith observability
- PDF / URL ingestion
- Bulk ingestion
- API key management
- Escalation resolution endpoints
