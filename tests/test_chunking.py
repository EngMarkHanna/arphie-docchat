"""Tests for chunking and chunk-id assignment."""
from __future__ import annotations

from langchain_core.documents import Document

from rag.chunking import chunk_documents
from rag.config import Settings


def _doc(text: str, source: str = "x.txt") -> Document:
    return Document(page_content=text, metadata={"source": source})


def test_chunk_ids_are_monotonic_from_zero():
    settings = Settings(chunk_size=50, chunk_overlap=0)
    docs = [_doc("a" * 200)]
    chunks = chunk_documents(docs, settings, start_chunk_id=0)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert ids == list(range(len(chunks)))


def test_chunk_ids_continue_from_offset():
    """``extend_index`` relies on chunk ids continuing past the existing pool."""
    settings = Settings(chunk_size=50, chunk_overlap=0)
    docs = [_doc("a" * 200)]
    chunks = chunk_documents(docs, settings, start_chunk_id=100)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert ids[0] == 100
    assert ids == list(range(100, 100 + len(chunks)))


def test_metadata_preserved():
    settings = Settings(chunk_size=50, chunk_overlap=0)
    chunks = chunk_documents([_doc("hello world", "foo.md")], settings)
    assert all(c.metadata["source"] == "foo.md" for c in chunks)


def test_short_doc_yields_one_chunk():
    settings = Settings(chunk_size=500, chunk_overlap=0)
    chunks = chunk_documents([_doc("short text")], settings)
    assert len(chunks) == 1
    assert chunks[0].page_content == "short text"
