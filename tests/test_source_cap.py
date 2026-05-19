"""Tests for the per-source diversity cap.

Pinned behavior:

* Single-source pool: cap is a no-op.
* Two-source pool: each source gets at most ceil(k/2).
* Many-source pool: each source gets at most ``min_per_source``, with the
  relax pass filling remaining slots from highest-score overflow.
* Empty input returns an empty list cleanly.
"""
from __future__ import annotations

from rag.models import RetrievedChunk
from rag.source_cap import cap_by_source


def _chunk(source: str, chunk_id: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(source=source, page=None, chunk_id=chunk_id, text="x", score=score)


def test_empty_input_returns_empty():
    assert cap_by_source([], k=5) == []


def test_single_source_is_noop():
    chunks = [_chunk("a.pdf", i, 1.0 - i * 0.1) for i in range(8)]
    out = cap_by_source(chunks, k=5)
    assert len(out) == 5
    assert [c.chunk_id for c in out] == [0, 1, 2, 3, 4]


def test_two_sources_split_balanced():
    chunks = (
        [_chunk("a.pdf", i, 1.0 - i * 0.01) for i in range(10)]
        + [_chunk("b.pdf", 100 + i, 0.5 - i * 0.01) for i in range(10)]
    )
    chunks.sort(key=lambda c: c.score, reverse=True)
    out = cap_by_source(chunks, k=4)
    by_source = {"a.pdf": 0, "b.pdf": 0}
    for c in out:
        by_source[c.source] += 1
    assert by_source == {"a.pdf": 2, "b.pdf": 2}


def test_many_sources_relax_fills_remaining_slots():
    """20 sources, k=6, min_cap=2.

    First pass takes 1 from each source (capped by min_per_source=2 but only
    one chunk per source available); since k=6 we fill from the highest
    scoring 6 sources. Verifies the relax pass doesn't double-count.
    """
    chunks = [_chunk(f"s{i}.pdf", i, 1.0 - i * 0.01) for i in range(20)]
    out = cap_by_source(chunks, k=6, min_per_source=2)
    assert len(out) == 6
    # All from distinct sources because each source has only one chunk.
    assert len({c.source for c in out}) == 6


def test_explicit_max_per_source_overrides_auto():
    chunks = (
        [_chunk("a.pdf", i, 1.0 - i * 0.01) for i in range(5)]
        + [_chunk("b.pdf", 100 + i, 0.5 - i * 0.01) for i in range(5)]
    )
    chunks.sort(key=lambda c: c.score, reverse=True)
    out = cap_by_source(chunks, k=4, max_per_source=1)
    counts: dict[str, int] = {}
    for c in out:
        counts[c.source] = counts.get(c.source, 0) + 1
    # Cap of 1 per source means we get at most 1 from each before relax fills the rest.
    assert counts["a.pdf"] >= 1 and counts["b.pdf"] >= 1
    assert sum(counts.values()) == 4


def test_preserves_score_order_within_first_pass():
    """With an explicit cap of 1 per source, the second a.pdf chunk is held
    in overflow and only enters via the relax pass — so the first-pass
    output is the highest-score chunk from each distinct source."""
    chunks = [
        _chunk("a.pdf", 1, 0.9),
        _chunk("a.pdf", 2, 0.8),
        _chunk("b.pdf", 3, 0.7),
    ]
    out = cap_by_source(chunks, k=2, max_per_source=1)
    assert [c.chunk_id for c in out] == [1, 3]
