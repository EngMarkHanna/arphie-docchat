"""Wire the agent's nodes into a LangGraph ``StateGraph``.

The graph itself is small. All logic lives in ``rag/nodes/``; this file just
declares the topology and binds dependencies onto each node.

Topology::

    contextualize → retrieve → strong? ─yes→ answer → END
                                  │
                                  no
                                  ▼
                              rewrite → answer → END

Checkpointing: ``MemorySaver`` keeps state per ``thread_id`` so multi-turn
sessions retain history. The contextualize node consumes that history to turn
follow-ups into standalone queries before retrieval.
"""
from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .config import Settings, settings_from_env
from .deps import AgentDeps
from .nodes import (
    answer_node,
    contextualize_node,
    retrieve_node,
    rewrite_node,
    should_rewrite,
)
from .reranker import CrossEncoderReranker, Reranker
from .state import GraphState
from .trace import RetrievalTrace

# Node name must not collide with any GraphState field, so we can't just call
# this "answer" — that's a state key.
ANSWER_NODE = "compose_answer"


def _default_chat_llm(settings: Settings) -> ChatOpenAI:
    # GPT-5.x reasoning models reject non-default temperature, so we omit it.
    return ChatOpenAI(model=settings.chat_model, max_tokens=settings.max_tokens)


def _default_rewrite_llm(settings: Settings) -> ChatOpenAI:
    # Smaller cap for the auxiliary LLM calls (contextualize, rewrite).
    return ChatOpenAI(model=settings.chat_model, max_tokens=500)


def build_agent(
    vectorstore: FAISS,
    trace: RetrievalTrace,
    *,
    settings: Settings | None = None,
    reranker: Reranker | None = None,
    chat_llm: ChatOpenAI | None = None,
    rewrite_llm: ChatOpenAI | None = None,
) -> CompiledStateGraph:
    """Compile the RAG graph with the given dependencies.

    Every dependency has a default; override any of them to plug in mocks for
    tests or alternative implementations (different reranker, smaller model).
    """
    settings = settings or settings_from_env()
    deps = AgentDeps(
        vectorstore=vectorstore,
        reranker=reranker or CrossEncoderReranker(settings.rerank_model),
        chat_llm=chat_llm or _default_chat_llm(settings),
        rewrite_llm=rewrite_llm or _default_rewrite_llm(settings),
        trace=trace,
        settings=settings,
    )

    g = StateGraph(GraphState)
    g.add_node("contextualize", lambda s: contextualize_node(s, deps))
    g.add_node("retrieve", lambda s: retrieve_node(s, deps))
    g.add_node("rewrite", lambda s: rewrite_node(s, deps))
    g.add_node(ANSWER_NODE, lambda s: answer_node(s, deps))

    g.set_entry_point("contextualize")
    g.add_edge("contextualize", "retrieve")
    g.add_conditional_edges(
        "retrieve",
        lambda s: should_rewrite(s, deps),
        {"rewrite": "rewrite", "answer": ANSWER_NODE},
    )
    g.add_edge("rewrite", ANSWER_NODE)
    g.add_edge(ANSWER_NODE, END)

    return g.compile(checkpointer=MemorySaver())
