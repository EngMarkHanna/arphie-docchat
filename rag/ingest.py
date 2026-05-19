"""Build and extend a FAISS index from a batch of (filename, bytes) inputs.

This module orchestrates: loaders → chunker → embeddings → FAISS. It does not
parse files itself (see ``loaders.py``) and does not split text itself (see
``chunking.py``). The single responsibility here is glue.
"""
from __future__ import annotations

from typing import Iterable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from .chunking import chunk_documents
from .config import Settings
from .loaders import LoaderRegistry, default_registry
from .models import IngestResult


def _embeddings(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embed_model)


def build_index(
    files: Iterable[tuple[str, bytes]],
    settings: Settings | None = None,
    registry: LoaderRegistry | None = None,
) -> IngestResult:
    """Index a fresh batch of files and return the resulting vectorstore.

    Files that fail to load (unreadable PDF, empty text, scanned PDF, etc.)
    are recorded in ``files_skipped`` with a human-readable reason rather
    than aborting the whole batch.
    """
    settings = settings or Settings()
    registry = registry or default_registry()

    docs: list[Document] = []
    indexed: list[str] = []
    skipped: list[tuple[str, str]] = []

    for name, data in files:
        try:
            docs.extend(registry.load(name, data))
            indexed.append(name)
        except Exception as e:
            skipped.append((name, str(e)))

    if not docs:
        raise RuntimeError("no documents could be loaded")

    chunks = chunk_documents(docs, settings, start_chunk_id=0)
    vs = FAISS.from_documents(chunks, _embeddings(settings))

    return IngestResult(
        vectorstore=vs,
        files_indexed=indexed,
        files_skipped=skipped,
        chunk_count=len(chunks),
    )


def extend_index(
    existing: IngestResult,
    files: Iterable[tuple[str, bytes]],
    settings: Settings | None = None,
    registry: LoaderRegistry | None = None,
) -> IngestResult:
    """Add previously-unseen files to ``existing`` in place.

    "Unseen" is matched on filename only. Re-uploading a filename whose
    contents have changed is flagged as already-indexed and skipped — this
    is a known limitation, called out in the README.
    """
    settings = settings or Settings()
    registry = registry or default_registry()

    already = set(existing.files_indexed)
    new_docs: list[Document] = []
    newly_indexed: list[str] = []
    skipped: list[tuple[str, str]] = []

    for name, data in files:
        if name in already:
            skipped.append((name, "already indexed"))
            continue
        try:
            new_docs.extend(registry.load(name, data))
            newly_indexed.append(name)
        except Exception as e:
            skipped.append((name, str(e)))

    if not new_docs:
        existing.files_skipped = skipped
        return existing

    chunks = chunk_documents(new_docs, settings, start_chunk_id=existing.chunk_count)
    existing.vectorstore.add_documents(chunks)
    existing.files_indexed = existing.files_indexed + newly_indexed
    existing.files_skipped = skipped
    existing.chunk_count += len(chunks)
    return existing
