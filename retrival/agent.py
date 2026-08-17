from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from openai import OpenAI

from .search import RetrievedChunk, retrieve

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))

SYSTEM_PROMPT = """\
You answer questions strictly from the user's uploaded documents.

Rules:
- Use the search_documents tool to find relevant passages before answering.
- If the first results are insufficient or only partially answer the question,
  search again with a reformulated query. Break compound questions into parts
  and search for each part.
- Answer ONLY from the retrieved passages. Do not use outside knowledge.
- If the documents do not contain the answer, say so plainly. Do not guess.
- Cite every claim with the source markers provided in the search results,
  like [S1] or [S2]. Place citations inline right after the claim they support.
- Be concise and factual. Prefer the document's own terms.
"""

# OpenAI function-calling tool schema.
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": (
            "Semantic search over the user's uploaded document chunks. "
            "Returns reranked passages, each tagged with a source marker like "
            "[S1]. Call multiple times with different queries if needed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A focused search query for one aspect of the question.",
                },
                "document_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional: restrict search to these document ids.",
                },
            },
            "required": ["query"],
        },
    },
}


@dataclass
class Source:
    marker: str
    chunk_id: int
    document_id: str
    page: int | None
    section: str | None
    text: str


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    iterations: int = 0


class _SourceRegistry:
    """Assigns stable [S#] markers across all searches in one question, so the
    same chunk keeps its marker and the model can cite consistently."""

    def __init__(self) -> None:
        self._by_chunk: dict[int, Source] = {}
        self._n = 0

    def add(self, chunk: RetrievedChunk) -> Source:
        if chunk.chunk_id in self._by_chunk:
            return self._by_chunk[chunk.chunk_id]
        self._n += 1
        src = Source(
            marker=f"S{self._n}",
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            page=chunk.page,
            section=chunk.section,
            text=chunk.text,
        )
        self._by_chunk[chunk.chunk_id] = src
        return src

    def used(self, answer_text: str) -> list[Source]:
        """Return only the sources actually cited in the final answer."""
        return [s for s in self._by_chunk.values() if f"[{s.marker}]" in answer_text]


def _format_results(chunks: list[RetrievedChunk], registry: _SourceRegistry) -> str:
    """Render retrieved chunks as text the model can read and cite."""
    if not chunks:
        return "No matching passages found."
    lines = []
    for c in chunks:
        src = registry.add(c)
        loc = []
        if c.section:
            loc.append(c.section)
        if c.page is not None:
            loc.append(f"page {c.page}")
        loc_str = f" ({', '.join(loc)})" if loc else ""
        lines.append(f"[{src.marker}] document {c.document_id}{loc_str}:\n{c.text}")
    return "\n\n".join(lines)


def answer_question(
    question: str,
    *,
    document_ids: list[str] | None = None,
    max_iterations: int = MAX_ITERATIONS,
) -> Answer:
    """Run the agentic RAG loop and return a grounded, cited answer."""
    client = OpenAI()  # reads OPENAI_API_KEY
    registry = _SourceRegistry()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=[SEARCH_TOOL],
            max_tokens=1024,
        )
        msg = resp.choices[0].message

        # No tool calls -> the model produced its final answer.
        if not msg.tool_calls:
            text = msg.content or ""
            return Answer(text=text, sources=registry.used(text), iterations=iterations)

        # Record the assistant turn (with its tool calls) before answering them.
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name,
                                 "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        # Execute each tool call and append a tool result message per call.
        for tc in msg.tool_calls:
            if tc.function.name == "search_documents":
                args = json.loads(tc.function.arguments or "{}")
                q = args.get("query", "")
                doc_filter = args.get("document_ids") or document_ids
                chunks = retrieve(q, document_ids=doc_filter)
                result_text = _format_results(chunks, registry)
            else:
                result_text = f"Unknown tool: {tc.function.name}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_text,
            })

    # Hit the iteration cap: force a final answer from what's been gathered.
    messages.append({
        "role": "user",
        "content": "Provide your best answer now from the passages already found, "
                   "citing sources. If they are insufficient, say so.",
    })
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, max_tokens=1024,
    )
    text = resp.choices[0].message.content or ""
    return Answer(text=text, sources=registry.used(text), iterations=iterations)