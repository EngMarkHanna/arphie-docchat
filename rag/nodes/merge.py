"""Merge candidate pools across multiple queries while preserving diversity.

Used by the rewrite branch when the original retrieval was weak: we fan out
into N variant queries, pool every chunk that came back, dedupe by chunk_id
(keeping the highest score wherever a chunk appears more than once), and then
apply the per-source cap so a single document can't dominate the merged top-k.
"""
from __future__ import annotations

from ..models import RetrievedChunk
from ..source_cap import cap_by_source


def dedup_top_k(
    all_chunks: list[RetrievedChunk],
    k: int,
    min_per_source: int = 2,
) -> list[RetrievedChunk]:
    best: dict[int, RetrievedChunk] = {}
    for c in all_chunks:
        existing = best.get(c.chunk_id)
        if existing is None or c.score > existing.score:
            best[c.chunk_id] = c
    sorted_chunks = sorted(best.values(), key=lambda c: c.score, reverse=True)
    return cap_by_source(sorted_chunks, k, min_per_source=min_per_source)
