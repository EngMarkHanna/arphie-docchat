"""Dependency container for the agent graph.

Every node receives a single ``AgentDeps`` argument rather than reaching out to
module-level globals or capturing state via closure. That makes the nodes
unit-testable in isolation and makes the graph wiring trivial.
"""
from __future__ import annotations

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel

from .config import Settings
from .reranker import Reranker
from .trace import RetrievalTrace


@dataclass(frozen=True)
class AgentDeps:
    vectorstore: FAISS
    reranker: Reranker
    chat_llm: BaseChatModel
    rewrite_llm: BaseChatModel
    trace: RetrievalTrace
    settings: Settings
