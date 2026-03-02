import httpx

from app.config import settings


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Call the OpenAI-compatible /embeddings endpoint."""
    url = f"{settings.embedding_api_url.rstrip('/')}/embeddings"
    headers = {"Content-Type": "application/json"}

    if settings.embedding_api_key:
        headers["Authorization"] = f"Bearer {settings.embedding_api_key}"

    payload = {"model": settings.embedding_model, "input": texts}

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()

    # Sort by index to guarantee order matches input.
    data = response.json()["data"]
    data.sort(key=lambda item: item["index"])

    return [item["embedding"] for item in data]
