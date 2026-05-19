"""First-pass retrieve, plus the conditional edge that decides on rewrite."""
from __future__ import annotations

from ..deps import AgentDeps
from ..retriever import search
from ..state import GraphState


def retrieve_node(state: GraphState, deps: AgentDeps) -> GraphState:
    q = state["question"]
    chunks = search(
        deps.vectorstore,
        q,
        reranker=deps.reranker,
        settings=deps.settings,
        k=deps.settings.final_k,
    )
    deps.trace.add(q, chunks)
    top = chunks[0].score if chunks else float("-inf")
    return {"chunks": chunks, "top_score": top}


def should_rewrite(state: GraphState, deps: AgentDeps) -> str:
    """Conditional-edge label: 'rewrite' if top score is weak, else 'answer'."""
    return "rewrite" if state.get("top_score", float("-inf")) < deps.settings.weak_score else "answer"
