# RAG System — From Scratch

A lightweight **Retrieval-Augmented Generation** pipeline built for learning.
No LangChain, no LlamaIndex — just direct API calls so you can see every byte that flows through the system.

| Component | Technology |
|-----------|------------|
| Vector DB | Qdrant |
| App Layer | Python + FastAPI |
| Embeddings | OpenAI-compatible API (`/v1/embeddings`) |
| LLM | OpenAI-compatible API (`/v1/chat/completions`) |
| Deployment | Docker Compose |

## Architecture

```
┌──────────┐    chunks    ┌───────────┐   vectors   ┌────────┐
│  /ingest │ ──────────▶  │ Embedding │ ──────────▶  │ Qdrant │
│          │              │    API    │              │        │
└──────────┘              └───────────┘              └────────┘

┌──────────┐   query vec  ┌───────────┐   top-k     ┌────────┐
│   /ask   │ ──────────▶  │  Qdrant   │ ──────────▶  │  LLM   │
│          │              │  search   │  (context)  │  API   │
└──────────┘              └───────────┘              └────────┘
```

## Quick Start

### 1. Configure

```bash
cp .env.example .env
# Edit .env with your API keys and endpoints
```

### 2. Run

```bash
docker compose up --build -d
```

This starts:
- **Qdrant** on `localhost:6333`
- **FastAPI app** on `localhost:8000`

### 3. Verify

```bash
curl http://localhost:8000/health
# → {"status":"ok"}
```

## Usage

### Ingest text (JSON body)

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It was constructed from 1887 to 1889 as the centerpiece of the 1889 World Fair. The tower is 330 metres tall and was the tallest man-made structure in the world until the Chrysler Building was completed in New York in 1930."
  }'
```

### Ingest a file

```bash
# Create a sample file
echo "Python is a high-level programming language created by Guido van Rossum. It was first released in 1991. Python emphasizes code readability with its use of significant indentation." > /tmp/sample.txt

curl -X POST http://localhost:8000/ingest/file \
  -F "file=@/tmp/sample.txt"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "When was the Eiffel Tower built?"}'
```

Expected response:

```json
{
  "answer": "According to the context [1], the Eiffel Tower was constructed from 1887 to 1889...",
  "sources": [
    {"text": "The Eiffel Tower is a wrought-iron lattice tower...", "score": 0.92}
  ]
}
```

## Project Structure

```
.
├── app/
│   ├── config.py        # Pydantic settings (reads .env)
│   ├── chunker.py       # Sliding-window text chunking
│   ├── embeddings.py    # OpenAI-compatible embeddings client (httpx)
│   ├── vector_store.py  # Qdrant CRUD operations
│   ├── llm.py           # LLM chat-completion client (httpx)
│   └── main.py          # FastAPI endpoints
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/ingest` | Ingest text (JSON: `{"text": "..."}`) |
| `POST` | `/ingest/file` | Ingest a `.txt` file upload |
| `POST` | `/ask` | Ask a question (JSON: `{"question": "..."}`) |

## API Docs

FastAPI auto-generates interactive docs at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## How It Works (Step by Step)

1. **Chunking** — Long text is split into overlapping windows (~512 chars). Overlap prevents information loss at boundaries.
2. **Embedding** — Each chunk is sent to the embedding API, which returns a dense vector (e.g. 768 floats).
3. **Storage** — Vectors + raw text are stored in Qdrant as "points" in a collection.
4. **Query embedding** — The user's question is embedded using the same model.
5. **Similarity search** — Qdrant finds the top-k most similar chunks by cosine distance.
6. **Augmented prompt** — Retrieved chunks are injected into the LLM prompt as context.
7. **Generation** — The LLM answers the question grounded in the retrieved context.
