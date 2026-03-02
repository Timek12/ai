import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.chunker import chunk_text
from app.code_splitter import get_language_for_file, split_code
from app.embeddings import embed_texts
from app.github import fetch_repo_files, parse_github_url
from app.llm import ask_llm
from app.vector_store import ensure_collection, search, upsert_chunks

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_collection()
    yield


app = FastAPI(
    title="RAG System",
    description="Lightweight Retrieval-Augmented Generation API.",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Schemas ---

class IngestTextRequest(BaseModel):
    text: str

class IngestResponse(BaseModel):
    chunks_stored: int
    files_processed: int = 0
    message: str

class IngestGitHubRequest(BaseModel):
    repo_url: str
    branch: str | None = None

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


# --- Health ---

@app.get("/health")
async def health():
    return {"status": "ok"}


# --- Ingest endpoints ---

@app.post("/ingest", response_model=IngestResponse)
async def ingest_text(body: IngestTextRequest):
    return await _ingest_pipeline(body.text)


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 text.")

    return await _ingest_pipeline(text)


@app.post("/ingest/github", response_model=IngestResponse)
async def ingest_github(body: IngestGitHubRequest):
    try:
        owner, repo = parse_github_url(body.repo_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        files = await fetch_repo_files(owner, repo, branch=body.branch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not files:
        raise HTTPException(status_code=400, detail="No text files found.")

    total_chunks = 0
    source = f"{owner}/{repo}"

    for file_info in files:
        content = file_info["content"]
        path = file_info["path"]

        # Use AST-aware CodeSplitter for recognised code files.
        language = get_language_for_file(path)
        if language:
            chunks = split_code(content, language)
            chunker_used = f"CodeSplitter ({language})"
        else:
            chunks = chunk_text(content)
            chunker_used = "text"

        if not chunks:
            continue

        vectors = await embed_texts(chunks)
        metadata = [
            {"source": source, "file": path, "chunker": chunker_used}
        ] * len(chunks)
        total_chunks += upsert_chunks(chunks, vectors, metadata=metadata)

    return IngestResponse(
        chunks_stored=total_chunks,
        files_processed=len(files),
        message=f"Ingested {total_chunks} chunks from {len(files)} files in {source}.",
    )


async def _ingest_pipeline(
    text: str, source: str | None = None, file_path: str | None = None,
) -> IngestResponse:
    """Shared pipeline: chunk → embed → store."""
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text to ingest.")

    vectors = await embed_texts(chunks)

    metadata = None
    if source or file_path:
        meta = {}
        if source:
            meta["source"] = source
        if file_path:
            meta["file"] = file_path
        metadata = [meta] * len(chunks)

    count = upsert_chunks(chunks, vectors, metadata=metadata)

    return IngestResponse(
        chunks_stored=count,
        message=f"Ingested {count} chunks.",
    )


# --- Ask endpoint ---

@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    query_vector = (await embed_texts([question]))[0]
    results = search(query_vector)

    if not results:
        return AskResponse(
            answer="No relevant documents found. Ingest some data first.",
            sources=[],
        )

    context_chunks = [r["text"] for r in results]
    answer = await ask_llm(question, context_chunks)

    return AskResponse(answer=answer, sources=results)
