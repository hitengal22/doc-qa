from __future__ import annotations

import os
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector

from ingestion.embeddings import Embedder, get_embedder
from .reranker import Reranker, get_reranker

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/docqa")

# Stage sizes: pull this many by vector similarity, keep this many after rerank.
VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", "40"))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "8"))


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: str
    text: str
    section: str | None
    page: int | None
    vector_score: float          # 1 - cosine_distance (higher = closer)
    rerank_score: float | None = None


def _get_conn() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    register_vector(conn)
    return conn


def vector_search(
    conn: psycopg.Connection,
    query_embedding: list[float],
    top_k: int = VECTOR_TOP_K,
    document_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Cosine-nearest chunks via the pgvector HNSW index (<=> is cosine dist)."""
    where = "WHERE document_id = ANY(%s)" if document_ids else ""
    sql = f"""
        SELECT id, document_id, text, section, page,
               1 - (embedding <=> %s::vector) AS score
        FROM chunks
        {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    bind: list = [query_embedding]                 # for the SELECT score
    if document_ids:
        bind.append(document_ids)                  # for the WHERE
    bind += [query_embedding, top_k]               # for ORDER BY, LIMIT

    rows = conn.execute(sql, bind).fetchall()
    return [
        RetrievedChunk(chunk_id=r[0], document_id=r[1], text=r[2],
                       section=r[3], page=r[4], vector_score=float(r[5]))
        for r in rows
    ]


def retrieve(
    query: str,
    *,
    conn: psycopg.Connection | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    document_ids: list[str] | None = None,
    vector_top_k: int = VECTOR_TOP_K,
    rerank_top_n: int = RERANK_TOP_N,
) -> list[RetrievedChunk]:
    own_conn = conn is None
    conn = conn or _get_conn()
    embedder = embedder or get_embedder()
    reranker = reranker or get_reranker()

    try:
        q_emb = embedder.embed_query(query)
        candidates = vector_search(conn, q_emb, vector_top_k, document_ids)
        if not candidates:
            return []

        ranked = reranker.rerank(query, [c.text for c in candidates], rerank_top_n)
        out: list[RetrievedChunk] = []
        for r in ranked:
            c = candidates[r.index]
            c.rerank_score = r.score
            out.append(c)
        return out
    finally:
        if own_conn:
            conn.close()