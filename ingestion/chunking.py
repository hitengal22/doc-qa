from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .parsers import Block, BlockType


@dataclass
class Chunk:
    text: str                      # what actually gets embedded
    index: int                     # position within the document
    section: Optional[str] = None  # heading path for context + citation
    page: Optional[int] = None
    block_types: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:  # pragma: no cover
    def count_tokens(text: str) -> int:
        return max(1, int(len(text.split()) * 1.3))



@dataclass
class ChunkConfig:
    max_tokens: int = 512       # target ceiling per chunk
    min_tokens: int = 64        # don't emit tiny slivers; keep merging below this
    overlap_tokens: int = 64    # carried from the tail of the previous chunk
    hard_table_max: int = 900   # tables may run a bit larger before forced split


def chunk_document(blocks: list[Block], config: ChunkConfig | None = None) -> list[Chunk]:
    """Turn parsed blocks into context-aware chunks."""
    cfg = config or ChunkConfig()
    chunks: list[Chunk] = []
    idx = 0

    buf: list[Block] = []
    buf_tokens = 0
    current_section: Optional[str] = None
    current_page: Optional[int] = None

    def flush() -> None:
        nonlocal buf, buf_tokens, idx
        if not buf:
            return
        text = _join_blocks(buf)
        if not text.strip():
            buf, buf_tokens = [], 0
            return
        chunk = Chunk(
            text=text,
            index=idx,
            section=current_section,
            page=current_page,
            block_types=sorted({b.type.value for b in buf}),
        )

        if current_section and current_section.lower() not in text.lower()[:len(current_section) + 5]:
            chunk.text = f"[{current_section}]\n{text}"
        chunks.append(chunk)
        idx += 1

        # Seed the next buffer with an overlap tail from this chunk.
        tail = _overlap_tail(text, cfg.overlap_tokens)
        buf = [Block(text=tail, type=BlockType.PARAGRAPH,
                     section=current_section, page=current_page)] if tail else []
        buf_tokens = count_tokens(tail) if tail else 0

    for block in blocks:
        # Track section + page as we move through the document.
        if block.type == BlockType.HEADING:
            current_section = block.section or block.text
        if block.page is not None:
            current_page = block.page

        block_tokens = count_tokens(block.text)

        # Tables and slides are kept whole when they fit -- context matters.
        if block.type in (BlockType.TABLE, BlockType.SLIDE):
            if block_tokens <= cfg.hard_table_max:
                flush()  # close whatever prose was buffering
                chunks.append(Chunk(
                    text=(f"[{current_section}]\n{block.text}" if current_section else block.text),
                    index=idx, section=current_section, page=block.page or current_page,
                    block_types=[block.type.value], meta=dict(block.meta),
                ))
                idx += 1
                continue
            # Oversized table: split by rows, still repeating context.
            for piece in _split_table_by_rows(block, cfg.hard_table_max):
                chunks.append(Chunk(
                    text=(f"[{current_section}]\n{piece}" if current_section else piece),
                    index=idx, section=current_section, page=block.page or current_page,
                    block_types=[BlockType.TABLE.value], meta=dict(block.meta),
                ))
                idx += 1
            continue

        # A single prose block bigger than the budget: split on sentences.
        if block_tokens > cfg.max_tokens:
            flush()
            for piece in _split_prose_by_sentences(block.text, cfg.max_tokens):
                buf = [Block(text=piece, type=block.type,
                             section=current_section, page=current_page)]
                buf_tokens = count_tokens(piece)
                flush()
            continue

        # Normal case: would adding this block overflow the budget?
        if buf_tokens + block_tokens > cfg.max_tokens and buf_tokens >= cfg.min_tokens:
            flush()

        buf.append(block)
        buf_tokens += block_tokens

    flush()
    # Drop the trailing overlap-only chunk if it added nothing new.
    return _dedupe_trailing(chunks)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _join_blocks(blocks: list[Block]) -> str:
    return "\n\n".join(b.text for b in blocks if b.text.strip())


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    """Return the last ~overlap_tokens worth of text, snapped to a sentence."""
    if overlap_tokens <= 0:
        return ""
    sentences = _sentences(text)
    tail, tokens = [], 0
    for sent in reversed(sentences):
        t = count_tokens(sent)
        if tokens + t > overlap_tokens and tail:
            break
        tail.insert(0, sent)
        tokens += t
    return " ".join(tail).strip()


def _split_prose_by_sentences(text: str, max_tokens: int) -> list[str]:
    """Greedily pack sentences into <= max_tokens pieces."""
    pieces, cur, cur_tok = [], [], 0
    for sent in _sentences(text):
        t = count_tokens(sent)
        if cur_tok + t > max_tokens and cur:
            pieces.append(" ".join(cur))
            cur, cur_tok = [], 0
        # A single monster sentence longer than the budget: hard-wrap it.
        if t > max_tokens:
            if cur:
                pieces.append(" ".join(cur))
                cur, cur_tok = [], 0
            pieces.extend(_hard_wrap(sent, max_tokens))
            continue
        cur.append(sent)
        cur_tok += t
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _split_table_by_rows(block: Block, max_tokens: int) -> list[str]:
    """Split an oversized table, repeating the header row in every piece."""
    lines = block.text.split("\n")
    if not lines:
        return [block.text]
    header = lines[0]
    body = lines[1:]
    pieces, cur, cur_tok = [], [header], count_tokens(header)
    for row in body:
        t = count_tokens(row)
        if cur_tok + t > max_tokens and len(cur) > 1:
            pieces.append("\n".join(cur))
            cur, cur_tok = [header], count_tokens(header)
        cur.append(row)
        cur_tok += t
    if len(cur) > 1:
        pieces.append("\n".join(cur))
    return pieces


def _hard_wrap(text: str, max_tokens: int) -> list[str]:
    """Last-resort word-level wrap for a sentence that exceeds the budget."""
    words = text.split()
    pieces, cur = [], []
    for w in words:
        cur.append(w)
        if count_tokens(" ".join(cur)) >= max_tokens:
            pieces.append(" ".join(cur))
            cur = []
    if cur:
        pieces.append(" ".join(cur))
    return pieces


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _sentences(text: str) -> list[str]:
    parts = _SENT_RE.split(text.replace("\n", " "))
    return [p.strip() for p in parts if p.strip()]


def _dedupe_trailing(chunks: list[Chunk]) -> list[Chunk]:
    """Remove a final chunk that is purely leftover overlap (no new content)."""
    if len(chunks) >= 2 and chunks[-1].text.strip() in chunks[-2].text:
        return chunks[:-1]
    return chunks