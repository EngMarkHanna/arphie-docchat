"""Reranker abstraction.

Embedding similarity is noisy at the top of the result list — a cross-encoder
that scores ``(query, chunk)`` directly typically reorders the top-k more
faithfully. Wrapping this behind a ``Reranker`` protocol lets us swap models
or stub the reranker entirely in tests without touching the retrieval code.

NOTE on import order: ``sentence_transformers`` is imported at module level
on purpose. On Windows, FAISS bundles Intel MKL's OpenMP runtime
(``libiomp5md.dll``) and torch bundles LLVM's (``libomp140.x86_64.dll``);
loading FAISS first and then torch raises OMP error #15. Importing torch
first via sentence_transformers avoids the conflict. Do not "fix" this by
deferring the import inside ``score``.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


@runtime_checkable
class Reranker(Protocol):
    """Score a list of candidate documents against a query."""

    def score(self, query: str, candidates: list[Document]) -> list[float]:
        ...


class CrossEncoderReranker:
    """Local sentence-transformers cross-encoder.

    The model itself is still loaded lazily on first ``score`` call (model
    weights download, ~80MB), but the ``sentence_transformers`` package is
    imported up front to fix the OpenMP load order on Windows.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: CrossEncoder | None = None

    def score(self, query: str, candidates: list[Document]) -> list[float]:
        if not candidates:
            return []
        if self._model is None:
            self._model = CrossEncoder(self._model_name)
        pairs = [(query, d.page_content) for d in candidates]
        scores = self._model.predict(pairs)
        return [float(s) for s in scores]
