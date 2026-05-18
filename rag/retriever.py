"""Retrieve from FAISS, rerank with a local cross-encoder, return chunks + scores.

The retrieval trace (queries + scored chunks) is appended to a module-level list
so the UI can show 'why the agent answered what it answered'.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FETCH_K = 20
RETURN_K = 5
WEAK_SCORE_THRESHOLD = 0.0  # cross-encoder logit; <0 is generally weak

_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


@dataclass
class RetrievedChunk:
    source: str
    page: int | None
    chunk_id: int
    text: str
    score: float


@dataclass
class RetrievalTrace:
    calls: list[dict[str, Any]] = field(default_factory=list)
    final_keys: set[str] = field(default_factory=set)

    @staticmethod
    def _key(source: str, page: int | None, chunk_id: int) -> str:
        return f"{source}|{page}|{chunk_id}"

    def add(self, query: str, results: list[RetrievedChunk]) -> None:
        self.calls.append(
            {
                "query": query,
                "results": [
                    {
                        "source": r.source,
                        "page": r.page,
                        "chunk_id": r.chunk_id,
                        "score": r.score,
                        "text": r.text,
                        "sent_to_model": self._key(r.source, r.page, r.chunk_id) in self.final_keys,
                    }
                    for r in results
                ],
            }
        )

    def set_final_chunks(self, chunks: list[RetrievedChunk]) -> None:
        self.final_keys = {self._key(c.source, c.page, c.chunk_id) for c in chunks}
        for call in self.calls:
            for result in call["results"]:
                key = self._key(result["source"], result["page"], result["chunk_id"])
                result["sent_to_model"] = key in self.final_keys

    def clear(self) -> None:
        self.calls.clear()
        self.final_keys.clear()


def cap_by_source(
    chunks_sorted_by_score: list["RetrievedChunk"],
    k: int,
    max_per_source: int | None = None,
) -> list["RetrievedChunk"]:
    """Take top-k while respecting a per-source cap, falling back when needed.

    If max_per_source is None, auto-compute as ceil(k / unique_sources) FLOORED
    at MIN_CAP. So:
      - 1 source in pool → cap=k → no effective cap
      - 2 sources → cap=ceil(k/2) → balanced split
      - 3+ sources → cap=ceil(k/N), but never less than MIN_CAP
    The floor matters at high source counts: without it, a 20-source pool would
    cap at 1 per source, giving 6 isolated chunks with no context for any topic.
    The fallback pass relaxes the cap when there genuinely aren't enough
    diverse alternatives to fill k slots.
    """
    MIN_CAP = 2
    if not chunks_sorted_by_score:
        return []
    if max_per_source is None:
        unique_sources = len({c.source for c in chunks_sorted_by_score})
        max_per_source = max(MIN_CAP, math.ceil(k / unique_sources))

    selected: list[RetrievedChunk] = []
    counts: dict[str, int] = {}
    overflow: list[RetrievedChunk] = []
    for c in chunks_sorted_by_score:
        if len(selected) >= k:
            break
        if counts.get(c.source, 0) < max_per_source:
            selected.append(c)
            counts[c.source] = counts.get(c.source, 0) + 1
        else:
            overflow.append(c)
    for c in overflow:
        if len(selected) >= k:
            break
        selected.append(c)
    return selected


def search(
    vs: FAISS,
    query: str,
    k: int = RETURN_K,
    max_per_source: int | None = None,
) -> list[RetrievedChunk]:
    candidates = vs.similarity_search(query, k=FETCH_K)
    if not candidates:
        return []

    reranker = _get_reranker()
    pairs = [(query, d.page_content) for d in candidates]
    scores = reranker.predict(pairs)

    scored = list(zip(scores, candidates))
    scored.sort(key=lambda x: x[0], reverse=True)

    all_reranked = [
        RetrievedChunk(
            source=d.metadata.get("source", "?"),
            page=d.metadata.get("page"),
            chunk_id=d.metadata.get("chunk_id", -1),
            text=d.page_content,
            score=float(s),
        )
        for s, d in scored
    ]
    return cap_by_source(all_reranked, k, max_per_source)


def format_chunks_for_llm(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "NO_RESULTS"
    parts = []
    for c in chunks:
        loc = f"{c.source}" + (f" p.{c.page}" if c.page else "") + f" #c{c.chunk_id}"
        parts.append(f"[{loc} | score={c.score:.2f}]\n{c.text}")
    return "\n\n---\n\n".join(parts)
