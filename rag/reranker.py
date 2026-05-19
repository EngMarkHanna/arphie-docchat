"""Reranker abstraction.

Embedding similarity is noisy at the top of the result list — a cross-encoder
that scores ``(query, chunk)`` directly typically reorders the top-k more
faithfully. Wrapping this behind a ``Reranker`` protocol lets us swap models
or stub the reranker entirely in tests without touching the retrieval code.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from langchain_core.documents import Document


@runtime_checkable
class Reranker(Protocol):
    """Score a list of candidate documents against a query."""

    def score(self, query: str, candidates: list[Document]) -> list[float]:
        ...


class CrossEncoderReranker:
    """Local sentence-transformers cross-encoder, lazily loaded.

    The model is loaded on first ``score`` call rather than at construction so
    importing this module — including from tests — is cheap and offline-safe.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: object | None = None  # CrossEncoder, but typed loosely to defer import

    def score(self, query: str, candidates: list[Document]) -> list[float]:
        if not candidates:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name)
        pairs = [(query, d.page_content) for d in candidates]
        scores = self._model.predict(pairs)  # type: ignore[union-attr]
        return [float(s) for s in scores]
