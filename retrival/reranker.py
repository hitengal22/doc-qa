from __future__ import annotations

import os
import cohere
from dataclasses import dataclass
from typing import Protocol
from dotenv import load_dotenv

load_dotenv()

@dataclass
class RerankResult:
    index: int      # position in the input candidate list
    score: float    # higher = more relevant


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str],
               top_n: int) -> list[RerankResult]: ...

class CohereReranker:
    def __init__(self, model: str = "rerank-v3.5"):
        self.client = cohere.Client(os.environ["COHERE_API_KEY"])
        self.model = model

    def rerank(self, query: str, documents: list[str],
               top_n: int) -> list[RerankResult]:
        if not documents:
            return []
        resp = self.client.rerank(
            model=self.model,
            query=query,
            documents=documents,
            top_n=min(top_n, len(documents)),
        )
        return [RerankResult(index=r.index, score=r.relevance_score)
                for r in resp.results]

def get_reranker() -> Reranker:
    return CohereReranker(os.getenv("RERANK_MODEL", "rerank-v3.5"))