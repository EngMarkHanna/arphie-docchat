"""Project-owned data types.

These are deliberately small. Anything that crosses a module boundary should
travel as one of these types rather than as a raw dict or a langchain object,
so the contract between modules stays explicit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid runtime import cycle / heavy import for type hints only
    from langchain_community.vectorstores import FAISS


@dataclass(frozen=True)
class RetrievedChunk:
    """A single reranked passage as returned by the retriever."""
    source: str
    page: int | None
    chunk_id: int
    text: str
    score: float

    def location(self) -> str:
        """Human-readable citation like ``risk.pdf p.3 #c34``."""
        page = f" p.{self.page}" if self.page else ""
        return f"{self.source}{page} #c{self.chunk_id}"

    def key(self) -> str:
        """Stable identity for tracking which chunks were sent to the model."""
        return f"{self.source}|{self.page}|{self.chunk_id}"


@dataclass
class IngestResult:
    """Outcome of building or extending an index over a batch of files."""
    vectorstore: "FAISS"
    files_indexed: list[str] = field(default_factory=list)
    files_skipped: list[tuple[str, str]] = field(default_factory=list)
    chunk_count: int = 0
