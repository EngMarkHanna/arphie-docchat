"""Tests for the retrieval trace.

The trace's contract is:

* ``add`` records each query and its results.
* ``set_final`` marks which chunks reached the answer model, by stable key.
* ``was_sent`` answers per-chunk lookups against the most recent final set.
* ``snapshot`` decouples a stored copy from later mutation.
"""
from __future__ import annotations

from rag.models import RetrievedChunk
from rag.trace import RetrievalTrace


def _chunk(source: str, chunk_id: int, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(source=source, page=None, chunk_id=chunk_id, text="x", score=score)


def test_add_appends_a_call():
    trace = RetrievalTrace()
    trace.add("hello", [_chunk("a.pdf", 1)])
    assert len(trace.calls) == 1
    assert trace.calls[0].query == "hello"
    assert trace.calls[0].results[0].chunk_id == 1


def test_was_sent_after_set_final():
    trace = RetrievalTrace()
    sent = _chunk("a.pdf", 1)
    dropped = _chunk("a.pdf", 2)
    trace.add("q", [sent, dropped])
    trace.set_final([sent])
    assert trace.was_sent(sent)
    assert not trace.was_sent(dropped)


def test_set_final_replaces_previous_final_keys():
    trace = RetrievalTrace()
    a, b = _chunk("a.pdf", 1), _chunk("a.pdf", 2)
    trace.set_final([a])
    trace.set_final([b])
    assert not trace.was_sent(a)
    assert trace.was_sent(b)


def test_clear_resets_state():
    trace = RetrievalTrace()
    trace.add("q", [_chunk("a.pdf", 1)])
    trace.set_final([_chunk("a.pdf", 1)])
    trace.clear()
    assert trace.calls == []
    assert trace.final_keys == set()


def test_snapshot_isolates_from_later_mutation():
    """A snapshot stored on a chat message must not change when the live trace does."""
    trace = RetrievalTrace()
    trace.add("q1", [_chunk("a.pdf", 1)])
    trace.set_final([_chunk("a.pdf", 1)])

    snap = trace.snapshot()

    trace.clear()
    trace.add("q2", [_chunk("b.pdf", 99)])

    assert len(snap.calls) == 1
    assert snap.calls[0].query == "q1"
    assert snap.was_sent(_chunk("a.pdf", 1))
