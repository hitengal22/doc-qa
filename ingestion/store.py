"""
store.py
--------
Postgres + pgvector persistence for a SINGLE-USER POC.

What single-user changes vs the multi-tenant design:
  - No users table, no notebook_id / user_id columns, no tenant filter on
    retrieval. A "document" is the only owning entity; chunks belong to a
    document, full stop.
  - Retrieval later just searches all chunks (optionally filtered to a set of
    document_ids the UI has selected) -- no isolation boundary to enforce.

Two tables only:
  documents : one row per uploaded file, carries the processing status.
  chunks    : the embedded chunks, FK -> documents, with an HNSW vector index.
"""

from __future__ import annotations

import json
import os
from typing import Iterable

import psycopg
from pgvector.psycopg import register_vector

# Must match the embedder's output dim:
#   text-embedding-3-small = 1536, -large = 3072, bge-large-en-v1.5 = 1024
EMBED_DIM = int(os.getenv("EMBED_DIM", "1536"))
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/docqa")


def get_conn() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    """Create the extension, tables, and vector index if absent."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id          TEXT PRIMARY KEY,
            filename    TEXT,
            file_type   TEXT,
            status      TEXT NOT NULL DEFAULT 'pending',
            error       TEXT,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id           BIGSERIAL PRIMARY KEY,
            document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index  INT  NOT NULL,
            text         TEXT NOT NULL,
            embedding    vector({EMBED_DIM}),
            section      TEXT,
            page         INT,
            block_types  TEXT[],
            meta         JSONB,
            UNIQUE (document_id, chunk_index)
        )
        """
    )
    # HNSW index for cosine similarity search at query time.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )


def ensure_document(conn: psycopg.Connection, doc_id: str,
                    filename: str, file_type: str) -> None:
    """Upsert the document row (Node may have created it already)."""
    conn.execute(
        """
        INSERT INTO documents (id, filename, file_type, status)
        VALUES (%s, %s, %s, 'pending')
        ON CONFLICT (id) DO NOTHING
        """,
        (doc_id, filename, file_type),
    )


def set_status(conn: psycopg.Connection, doc_id: str,
               status: str, error: str | None = None) -> None:
    """Update processing status so the UI can poll it."""
    conn.execute(
        "UPDATE documents SET status=%s, error=%s, updated_at=now() WHERE id=%s",
        (status, error, doc_id),
    )


def store_chunks(conn: psycopg.Connection, chunks: Iterable) -> int:
    chunks = list(chunks)
    if not chunks:
        return 0
    doc_id = chunks[0].document_id

    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE document_id=%s", (doc_id,))
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks
                    (document_id, chunk_index, text, embedding,
                     section, page, block_types, meta)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        c.document_id, c.index, c.text, c.embedding,
                        c.section, c.page, c.block_types, json.dumps(c.meta),
                    )
                    for c in chunks
                ],
            )
    return len(chunks)