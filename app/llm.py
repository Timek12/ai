import httpx

from app.config import settings

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant. "
    "Answer the user's question using ONLY the provided context. "
    "If the context does not contain enough information, say: "
    '"I don\'t have enough information to answer that." '
    "Always cite which piece of context you relied on."
)


def _build_user_message(question: str, context_chunks: list[str]) -> str:
    """Format retrieved chunks + question into a single user message."""
    numbered = "\n".join(
        f"[{i}] {chunk}" for i, chunk in enumerate(context_chunks, start=1)
    )
    return f"Context:\n{numbered}\n\nQuestion: {question}"


async def ask_llm(question: str, context_chunks: list[str]) -> str:
    """Send the augmented prompt to the LLM and return the answer."""
    url = f"{settings.llm_api_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}

    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": _build_user_message(question, context_chunks)},
    ]

    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]
