"""Tests for ``format_chunks_for_llm``.

The format is what the answer model literally sees; pinning it prevents
silent drift in the prompt.
"""
from __future__ import annotations

from rag.formatting import NO_RESULTS_MARKER, format_chunks_for_llm
from rag.models import RetrievedChunk


def test_empty_list_returns_marker():
    assert format_chunks_for_llm([]) == NO_RESULTS_MARKER


def test_single_chunk_includes_location_and_score():
    chunk = RetrievedChunk(source="risk.pdf", page=3, chunk_id=34, text="Hello.", score=0.87)
    out = format_chunks_for_llm([chunk])
    assert "[risk.pdf p.3 #c34" in out
    assert "score=0.87" in out
    assert "Hello." in out


def test_text_chunks_separated_by_horizontal_rule():
    chunks = [
        RetrievedChunk(source="a.txt", page=None, chunk_id=1, text="First.", score=0.5),
        RetrievedChunk(source="b.txt", page=None, chunk_id=2, text="Second.", score=0.4),
    ]
    out = format_chunks_for_llm(chunks)
    assert out.count("---") == 1
    assert out.index("First.") < out.index("Second.")


def test_chunk_without_page_omits_page_segment():
    chunk = RetrievedChunk(source="notes.md", page=None, chunk_id=7, text="x", score=0.1)
    out = format_chunks_for_llm([chunk])
    assert "[notes.md #c7" in out
    assert " p." not in out
