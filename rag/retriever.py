"""Hybrid retrieval: FAISS recall + cross-encoder rerank + per-source cap.

This module is intentionally a single function. All of its dependencies
(vector store, reranker, settings) are passed in. There are no module-level
caches or globals — the reranker handles its own lazy load behind the
``Reranker`` protocol.
"""
from __future__ import annotations

from langchain_community.vectorstores import FAISS

from .config import Settings
from .models import RetrievedChunk
from .reranker import Reranker
from .source_cap import cap_by_source


def search(
    vectorstore: FAISS,
    query: str,
    *,
    reranker: Reranker,
    settings: Settings,
    k: int | None = None,
    max_per_source: int | None = None,
) -> list[RetrievedChunk]:
    """Retrieve up to ``k`` chunks for ``query``, reranked and source-capped."""
    k = k if k is not None else settings.return_k

    candidates = vectorstore.similarity_search(query, k=settings.fetch_k)
    if not candidates:
        return []

    scores = reranker.score(query, candidates)
    scored = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

    reranked = [
        RetrievedChunk(
            source=d.metadata.get("source", "?"),
            page=d.metadata.get("page"),
            chunk_id=d.metadata.get("chunk_id", -1),
            text=d.page_content,
            score=float(s),
        )
        for s, d in scored
    ]
    return cap_by_source(
        reranked,
        k,
        max_per_source=max_per_source,
        min_per_source=settings.min_per_source_cap,
    )
