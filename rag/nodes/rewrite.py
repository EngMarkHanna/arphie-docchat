"""Rewrite-and-retry branch: fan out into N variant queries, then merge."""
from __future__ import annotations

from langchain_core.messages import HumanMessage

from ..deps import AgentDeps
from ..parsing import parse_rewrites_json
from ..prompts import REWRITE_PROMPT
from ..retriever import search
from ..state import GraphState
from .merge import dedup_top_k


def rewrite_node(state: GraphState, deps: AgentDeps) -> GraphState:
    settings = deps.settings
    resp = deps.rewrite_llm.invoke(
        [HumanMessage(REWRITE_PROMPT.format(n=settings.num_rewrites, q=state["question"]))]
    )
    variants = parse_rewrites_json(resp.content)[: settings.num_rewrites]

    merged = list(state.get("chunks") or [])
    for v in variants:
        results = search(
            deps.vectorstore,
            v,
            reranker=deps.reranker,
            settings=settings,
            k=settings.final_k,
        )
        deps.trace.add(v, results)
        merged.extend(results)

    top_chunks = dedup_top_k(merged, settings.final_k, min_per_source=settings.min_per_source_cap)
    top = top_chunks[0].score if top_chunks else float("-inf")
    return {"chunks": top_chunks, "top_score": top}
