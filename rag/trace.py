"""Retrieval trace: what was searched, what came back, what was sent to the model.

The trace is what powers the green/red chunk display in the UI. It is mutated
during a request (one append per FAISS query, plus one final ``set_final``
call) and read back when rendering. The shape is intentionally simple:
a list of ``TraceCall`` records, each holding the query string and its results.

Storing typed ``RetrievedChunk`` objects (rather than dicts) keeps the data
flow honest end-to-end. ``sent_to_model`` is computed at render time from the
``final_keys`` set, not stamped destructively onto each chunk.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import RetrievedChunk


@dataclass(frozen=True)
class TraceCall:
    query: str
    results: tuple[RetrievedChunk, ...]


@dataclass
class RetrievalTrace:
    calls: list[TraceCall] = field(default_factory=list)
    final_keys: set[str] = field(default_factory=set)

    def add(self, query: str, results: list[RetrievedChunk]) -> None:
        self.calls.append(TraceCall(query=query, results=tuple(results)))

    def set_final(self, chunks: list[RetrievedChunk]) -> None:
        self.final_keys = {c.key() for c in chunks}

    def clear(self) -> None:
        self.calls.clear()
        self.final_keys.clear()

    def was_sent(self, chunk: RetrievedChunk) -> bool:
        return chunk.key() in self.final_keys

    def snapshot(self) -> "RetrievalTrace":
        """Return a deep-enough copy that subsequent mutation won't affect it."""
        clone = RetrievalTrace()
        clone.calls = list(self.calls)
        clone.final_keys = set(self.final_keys)
        return clone
