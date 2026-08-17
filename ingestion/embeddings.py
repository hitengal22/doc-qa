from __future__ import annotations

import os
from typing import Protocol
from dotenv import load_dotenv

load_dotenv() 

class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class APIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small",
                 batch_size: int = 128):
        from openai import OpenAI
        self.client = OpenAI()  # reads OPENAI_API_KEY from env
        self.model = model
        self.batch_size = batch_size
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            # Preserve order: API returns items with .index.
            ordered = sorted(resp.data, key=lambda d: d.index)
            out.extend(d.embedding for d in ordered)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

def get_embedder() -> Embedder:
    return APIEmbedder(os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))