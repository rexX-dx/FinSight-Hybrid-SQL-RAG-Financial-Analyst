"""Cohere Rerank API wrapper for lightweight, zero-local-RAM reranking."""

from __future__ import annotations

import cohere

from src.config import Settings, get_settings
from src.retry import call_with_retry
from src.schemas import RetrievedChunk


class CohereReranker:
    """Reranks top-K retrieved chunks down to top-N using Cohere Rerank API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = cohere.ClientV2(api_key=self.settings.cohere_api_key)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank chunks by relevance to `query` and attach `rerank_score`."""
        if not chunks:
            return []

        effective_top_n = min(top_n or self.settings.rerank_top_n, len(chunks))
        documents = [chunk.text for chunk in chunks]

        def _call():
            return self._client.rerank(
                model=self.settings.cohere_rerank_model,
                query=query,
                documents=documents,
                top_n=effective_top_n,
            )

        response = call_with_retry(_call, operation="cohere_rerank")

        reranked: list[RetrievedChunk] = []
        for item in response.results:
            chunk = chunks[item.index]
            reranked.append(
                chunk.model_copy(
                    update={"rerank_score": round(float(item.relevance_score), 6)}
                )
            )

        reranked.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return reranked
