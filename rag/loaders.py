"""Document loaders dispatched by file extension.

Adding a new file format means writing one ``Loader`` and registering it. No
existing module needs to change.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import ClassVar, Iterable, Protocol, runtime_checkable

from langchain_core.documents import Document
from pypdf import PdfReader


@runtime_checkable
class Loader(Protocol):
    """A loader knows which extensions it handles and how to parse them."""

    extensions: ClassVar[frozenset[str]]

    def load(self, name: str, data: bytes) -> list[Document]:
        """Parse ``data`` into one or more LangChain ``Document``s.

        Implementations must raise ``ValueError`` with a human-readable reason
        when the file cannot be loaded (corrupt, empty, scanned PDF, etc.).
        Callers translate that into a "skipped" entry in the ingest result.
        """
        ...


class PdfLoader:
    extensions: ClassVar[frozenset[str]] = frozenset({".pdf"})

    def load(self, name: str, data: bytes) -> list[Document]:
        try:
            reader = PdfReader(io.BytesIO(data))
        except Exception as e:
            raise ValueError(f"unreadable pdf: {e}") from e

        docs: list[Document] = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                docs.append(
                    Document(page_content=text, metadata={"source": name, "page": i})
                )
        if not docs:
            raise ValueError("pdf has no extractable text (scanned?)")
        return docs


class TextLoader:
    extensions: ClassVar[frozenset[str]] = frozenset({".md", ".markdown", ".txt"})

    def load(self, name: str, data: bytes) -> list[Document]:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            # Non-UTF-8 input — decode with replacement so the user sees
            # something readable rather than an indexing error.
            text = data.decode("utf-8", errors="replace")
        if not text.strip():
            raise ValueError("empty file")
        return [Document(page_content=text, metadata={"source": name})]


class LoaderRegistry:
    """Maps file extension → loader, dispatching ``load`` by suffix."""

    def __init__(self, loaders: Iterable[Loader]) -> None:
        self._by_ext: dict[str, Loader] = {}
        for loader in loaders:
            for ext in loader.extensions:
                self._by_ext[ext.lower()] = loader

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset(self._by_ext)

    def load(self, name: str, data: bytes) -> list[Document]:
        ext = Path(name).suffix.lower()
        loader = self._by_ext.get(ext)
        if loader is None:
            raise ValueError(f"unsupported extension: {ext}")
        return loader.load(name, data)


def default_registry() -> LoaderRegistry:
    """Application's default loader set: PDF + Markdown/text."""
    return LoaderRegistry([PdfLoader(), TextLoader()])
