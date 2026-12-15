"""Qdrant (local Docker) policy retrieval and thread-isolated semantic memory.

Embeddings are computed locally with FastEmbed, so retrieval needs no cloud
access. Uses two collections on the shared Qdrant instance:
  * ``company-policy``  - store policy documents (RAG)
  * ``customer-memory`` - per-thread customer facts, scoped by ``thread_id``
"""
import uuid
from functools import lru_cache

from app.config import settings

DIM = 384  # BAAI/bge-small-en-v1.5
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
POLICY_COLLECTION = "company-policy"
MEMORY_COLLECTION = "customer-memory"


@lru_cache(maxsize=1)
def client():
    from qdrant_client import QdrantClient

    return QdrantClient(url=settings.qdrant_url)


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBED_MODEL)


def embedding(text):
    """Embed a single string (local, deterministic)."""
    vector = next(iter(_embedder().embed([text])))
    return [float(x) for x in vector]


def embedding_batch(texts):
    return [[float(x) for x in v] for v in _embedder().embed(list(texts))]


def _ensure_collection(name):
    from qdrant_client.models import Distance, VectorParams

    c = client()
    if not c.collection_exists(name):
        c.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=DIM, distance=Distance.COSINE),
        )
    return c


def ensure_index():
    """Create both collections if missing; returns the Qdrant client."""
    _ensure_collection(POLICY_COLLECTION)
    _ensure_collection(MEMORY_COLLECTION)
    return client()


@lru_cache(maxsize=1)
def index():
    return ensure_index()


def _point_id(namespace, key):
    """Qdrant point IDs must be UUIDs or ints; derive a stable UUID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{namespace}:{key}"))


def _query(collection, vector, limit, query_filter=None):
    from qdrant_client.models import Filter  # noqa: F401  (kept for callers)

    result = client().query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        with_payload=True,
        query_filter=query_filter,
    )
    return result.points


def seed_policies(docs):
    """Embed and upsert policy documents. Returns a small summary dict."""
    from qdrant_client.models import PointStruct

    c = _ensure_collection(POLICY_COLLECTION)
    texts = [f"{d['title']}\n{d['body']}" for d in docs]
    vectors = embedding_batch(texts)
    points = [
        PointStruct(
            id=_point_id(POLICY_COLLECTION, str(d["id"])),
            vector=v,
            payload={"id": str(d["id"]), "title": d["title"], "text": text},
        )
        for d, v, text in zip(docs, vectors, texts)
    ]
    if points:
        c.upsert(collection_name=POLICY_COLLECTION, points=points)
    return {"indexed": len(points), "collection": POLICY_COLLECTION}


def search_policies(question, top_k=4):
    """Return the most relevant policy texts for a question."""
    points = _query(POLICY_COLLECTION, embedding(question), top_k)
    return [p.payload["text"] for p in points if p.payload and p.payload.get("text")]


def upsert_fact(thread_id, key, value):
    """Store/refresh a customer fact, scoped to the thread."""
    from qdrant_client.models import PointStruct

    c = _ensure_collection(MEMORY_COLLECTION)
    text = f"{key}: {value}"
    c.upsert(
        collection_name=MEMORY_COLLECTION,
        points=[
            PointStruct(
                id=_point_id(f"{thread_id}", key),
                vector=embedding(text),
                payload={"text": text, "thread_id": thread_id, "key": key},
            )
        ],
    )


def search_memories(thread_id, question, top_k=5):
    """Return remembered facts for this thread relevant to the question."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    flt = Filter(must=[FieldCondition(key="thread_id", match=MatchValue(value=thread_id))])
    points = _query(MEMORY_COLLECTION, embedding(question), top_k, query_filter=flt)
    return [p.payload["text"] for p in points if p.payload and p.payload.get("text")]
