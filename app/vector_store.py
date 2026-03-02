import logging
import time
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings

logger = logging.getLogger(__name__)


def _get_client() -> QdrantClient:
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def ensure_collection(max_retries: int = 30, delay: float = 2.0) -> None:
    """Create the Qdrant collection if missing. Retries until Qdrant is ready."""
    for attempt in range(1, max_retries + 1):
        try:
            client = _get_client()
            existing = [c.name for c in client.get_collections().collections]

            if settings.qdrant_collection not in existing:
                client.create_collection(
                    collection_name=settings.qdrant_collection,
                    vectors_config=VectorParams(
                        size=settings.embedding_dimension,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info("Created collection '%s'", settings.qdrant_collection)
            else:
                logger.info("Collection '%s' already exists", settings.qdrant_collection)
            return
        except Exception as exc:
            logger.warning("Qdrant not ready (%d/%d): %s", attempt, max_retries, exc)
            if attempt == max_retries:
                raise RuntimeError(
                    f"Could not connect to Qdrant after {max_retries} attempts"
                ) from exc
            time.sleep(delay)


def upsert_chunks(
    texts: list[str],
    vectors: list[list[float]],
    metadata: list[dict] | None = None,
) -> int:
    """Store chunks + vectors in Qdrant. Returns number of points upserted."""
    client = _get_client()
    metadata = metadata or [{}] * len(texts)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={"text": text, **meta},
        )
        for text, vector, meta in zip(texts, vectors, metadata)
    ]

    client.upsert(collection_name=settings.qdrant_collection, points=points)
    return len(points)


def search(query_vector: list[float], top_k: int | None = None) -> list[dict]:
    """Find the top_k most similar chunks. Returns payload dicts with score."""
    top_k = top_k or settings.top_k
    client = _get_client()

    hits = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    return [{**hit.payload, "score": hit.score} for hit in hits.points]
