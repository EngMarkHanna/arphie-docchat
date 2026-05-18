"""Load mixed-format documents, chunk, embed, build FAISS index."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".pdf"}

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
EMBED_MODEL = "text-embedding-3-small"


@dataclass
class IngestResult:
    vectorstore: FAISS
    files_indexed: list[str]
    files_skipped: list[tuple[str, str]]
    chunk_count: int


def _read_pdf(data: bytes, name: str) -> list[Document]:
    docs: list[Document] = []
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"unreadable pdf: {e}") from e
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            docs.append(Document(page_content=text, metadata={"source": name, "page": i}))
    if not docs:
        raise ValueError("pdf has no extractable text (scanned?)")
    return docs


def _read_text(data: bytes, name: str) -> list[Document]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    if not text.strip():
        raise ValueError("empty file")
    return [Document(page_content=text, metadata={"source": name})]


def load_one(name: str, data: bytes) -> list[Document]:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        return _read_pdf(data, name)
    if ext in {".md", ".markdown", ".txt"}:
        return _read_text(data, name)
    raise ValueError(f"unsupported extension: {ext}")


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _chunk_documents(docs: list[Document], start_chunk_id: int) -> list[Document]:
    chunks = _splitter().split_documents(docs)
    for offset, c in enumerate(chunks):
        c.metadata["chunk_id"] = start_chunk_id + offset
    return chunks


def build_index(files: Iterable[tuple[str, bytes]]) -> IngestResult:
    """files: iterable of (filename, bytes). Returns IngestResult."""
    all_docs: list[Document] = []
    indexed: list[str] = []
    skipped: list[tuple[str, str]] = []

    for name, data in files:
        try:
            docs = load_one(name, data)
            all_docs.extend(docs)
            indexed.append(name)
        except Exception as e:
            skipped.append((name, str(e)))

    if not all_docs:
        raise RuntimeError("no documents could be loaded")

    chunks = _chunk_documents(all_docs, start_chunk_id=0)
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vs = FAISS.from_documents(chunks, embeddings)
    return IngestResult(vectorstore=vs, files_indexed=indexed, files_skipped=skipped, chunk_count=len(chunks))


def extend_index(existing: IngestResult, files: Iterable[tuple[str, bytes]]) -> IngestResult:
    """Add only previously-unseen files to an existing FAISS index, in place.

    "Unseen" is matched on filename. Re-uploading the same filename with edited
    content will be reported as already-indexed and skipped — a known limitation.
    Returns the same IngestResult instance with updated counts/lists.
    """
    already = set(existing.files_indexed)
    new_docs: list[Document] = []
    newly_indexed: list[str] = []
    skipped: list[tuple[str, str]] = []

    for name, data in files:
        if name in already:
            skipped.append((name, "already indexed"))
            continue
        try:
            docs = load_one(name, data)
            new_docs.extend(docs)
            newly_indexed.append(name)
        except Exception as e:
            skipped.append((name, str(e)))

    if not new_docs:
        # nothing to add; still update the skipped list so the UI can report it
        existing.files_skipped = skipped
        return existing

    chunks = _chunk_documents(new_docs, start_chunk_id=existing.chunk_count)
    existing.vectorstore.add_documents(chunks)
    existing.files_indexed = existing.files_indexed + newly_indexed
    existing.files_skipped = skipped
    existing.chunk_count += len(chunks)
    return existing
