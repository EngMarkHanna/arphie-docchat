"""Graph nodes as plain functions taking (state, deps).

Each node owns one concern. ``graph.py`` is responsible for wiring them up.
"""
from .answer import answer_node
from .contextualize import contextualize_node
from .merge import dedup_top_k
from .retrieve import retrieve_node, should_rewrite
from .rewrite import rewrite_node

__all__ = [
    "answer_node",
    "contextualize_node",
    "dedup_top_k",
    "retrieve_node",
    "rewrite_node",
    "should_rewrite",
]
