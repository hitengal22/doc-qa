from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import Chunk, ChunkConfig, chunk_document
from .embeddings import Embedder, get_embedder
from .parsers import parse


@dataclass
class EmbeddedChunk:
    document_id: str
    index: int
    text: str
    embedding: list[float]
    section: str | None
    page: int | None
    block_types: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def ingest_file(
    *,
    document_id: str,
    path: str,
    file_type: str,
    embedder: Embedder | None = None,
    config: ChunkConfig | None = None,
) -> list[EmbeddedChunk]:
    """Parse, chunk, and embed a single file. Returns embedded chunks."""
    embedder = embedder or get_embedder()

    # 1. Parse into structural blocks.
    blocks = parse(path, file_type)
    if not blocks:
        return []

    # 2. Context-aware chunking.
    chunks: list[Chunk] = chunk_document(blocks, config)
    if not chunks:
        return []

    # 3. Embed all chunk texts in batches.
    vectors = embedder.embed([c.text for c in chunks])

    # 4. Zip chunks with their vectors into persist-ready records.
    return [
        EmbeddedChunk(
            document_id=document_id,
            index=c.index,
            text=c.text,
            embedding=v,
            section=c.section,
            page=c.page,
            block_types=c.block_types,
            meta=c.meta,
        )
        for c, v in zip(chunks, vectors)
    ]