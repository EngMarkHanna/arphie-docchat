"""Tests for the conditional edge that decides whether to fan out into rewrites.

This is pure logic over ``state.top_score`` and ``settings.weak_score``, so it
can be tested without a real LLM, vectorstore, or reranker.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from rag.config import Settings
from rag.deps import AgentDeps
from rag.nodes import should_rewrite
from rag.trace import RetrievalTrace


def _deps(weak_score: float) -> AgentDeps:
    return AgentDeps(
        vectorstore=MagicMock(),
        reranker=MagicMock(),
        chat_llm=MagicMock(),
        rewrite_llm=MagicMock(),
        trace=RetrievalTrace(),
        settings=Settings(weak_score=weak_score),
    )


def test_strong_score_routes_to_answer():
    deps = _deps(weak_score=0.35)
    assert should_rewrite({"top_score": 0.9}, deps) == "answer"


def test_weak_score_routes_to_rewrite():
    deps = _deps(weak_score=0.35)
    assert should_rewrite({"top_score": 0.1}, deps) == "rewrite"


def test_score_exactly_at_threshold_is_strong():
    """Threshold check is ``< weak_score``, so equality counts as strong."""
    deps = _deps(weak_score=0.35)
    assert should_rewrite({"top_score": 0.35}, deps) == "answer"


def test_missing_score_routes_to_rewrite():
    """No retrieval results yet → top_score sentinel → rewrite."""
    deps = _deps(weak_score=0.35)
    assert should_rewrite({}, deps) == "rewrite"


def test_threshold_is_configurable():
    deps = _deps(weak_score=0.0)
    assert should_rewrite({"top_score": 0.05}, deps) == "answer"
