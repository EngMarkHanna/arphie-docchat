"""Per-source diversity cap for retrieved chunks.

The motivation: on multi-document questions the merged candidate pool often
skews toward a single source whose chunks dominate the score distribution.
Without a cap, the answer model only sees one document. With a too-aggressive
cap, single-topic answers thin out. The auto-cap below behaves as a no-op when
only one source is relevant.
"""
from __future__ import annotations

import math

from .models import RetrievedChunk


def cap_by_source(
    chunks_sorted_by_score: list[RetrievedChunk],
    k: int,
    max_per_source: int | None = None,
    min_per_source: int = 2,
) -> list[RetrievedChunk]:
    """Take top-k while respecting a per-source cap, with a relax-pass fallback.

    If ``max_per_source`` is None, auto-compute as ``ceil(k / unique_sources)``,
    floored at ``min_per_source``. So:

      - 1 source in pool → cap = k → no effective cap.
      - 2 sources → cap = ceil(k/2) → balanced split.
      - 3+ sources → cap = ceil(k/N), but never below ``min_per_source``.

    The floor matters at high source counts. Without it, a 20-source pool would
    cap at 1 per source, giving k isolated chunks with no context for any topic.

    The relax pass at the end re-admits overflow chunks when there genuinely
    aren't enough diverse alternatives to fill k slots.
    """
    if not chunks_sorted_by_score:
        return []

    if max_per_source is None:
        unique_sources = len({c.source for c in chunks_sorted_by_score})
        max_per_source = max(min_per_source, math.ceil(k / unique_sources))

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
