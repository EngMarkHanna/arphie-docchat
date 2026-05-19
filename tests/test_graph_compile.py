"""Smoke tests that the graph actually compiles.

This catches structural mistakes (e.g. node names colliding with state fields,
missing edges, unreachable nodes) without requiring a real vectorstore or LLM.
"""
from __future__ import annotations

from unittest.mock import MagicMock

from rag.graph import ANSWER_NODE, build_agent
from rag.state import GraphState
from rag.trace import RetrievalTrace


def test_graph_compiles_with_mocked_dependencies():
    graph = build_agent(
        vectorstore=MagicMock(),
        trace=RetrievalTrace(),
        reranker=MagicMock(),
        chat_llm=MagicMock(),
        rewrite_llm=MagicMock(),
    )
    assert "contextualize" in graph.nodes
    assert "retrieve" in graph.nodes
    assert "rewrite" in graph.nodes
    assert ANSWER_NODE in graph.nodes


def test_answer_node_name_does_not_collide_with_state_key():
    """LangGraph forbids node names that match state keys.

    ``GraphState`` has an ``answer`` field, so the answer-producing node must
    be called something else (currently ``compose_answer``). If anyone renames
    it back to ``"answer"``, graph compilation will explode at startup; this
    test makes that failure visible at unit-test time instead.
    """
    state_keys = set(GraphState.__annotations__.keys())
    assert ANSWER_NODE not in state_keys, (
        f"ANSWER_NODE='{ANSWER_NODE}' collides with GraphState field — "
        f"LangGraph will reject build_agent at runtime"
    )
