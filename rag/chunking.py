"""Document chunking, isolated from loading and embedding.

We assign every chunk a stable monotonic ``chunk_id`` so the UI can show
``#c34`` style citations and so the retrieval trace can identify chunks across
calls. ``start_chunk_id`` lets the caller append more chunks to an existing
index without colliding ids.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings


def make_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents(
    docs: list[Document],
    settings: Settings,
    start_chunk_id: int = 0,
) -> list[Document]:
    """Split ``docs`` into chunks and stamp a monotonic chunk_id on each."""
    chunks = make_splitter(settings).split_documents(docs)
    for offset, c in enumerate(chunks):
        c.metadata["chunk_id"] = start_chunk_id + offset
    return chunks
