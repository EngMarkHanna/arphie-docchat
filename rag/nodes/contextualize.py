"""Resolve pronouns/references in a follow-up question against chat history.

Without this node, retrieval on a follow-up like "what about the other one?"
searches the literal pronoun and returns garbage. We rewrite the question into
a standalone form before any retrieval happens, then update ``state.question``
so every downstream node sees the resolved query.
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from ..deps import AgentDeps
from ..prompts import CONTEXTUALIZE_PROMPT
from ..state import GraphState


def contextualize_node(state: GraphState, deps: AgentDeps) -> GraphState:
    history = state.get("messages") or []
    # The current turn's HumanMessage was just appended by the caller; ignore it.
    prior = [m for m in history[:-1] if isinstance(m, (HumanMessage, AIMessage))]
    if not prior:
        return {}

    convo_lines = []
    for m in prior[-deps.settings.history_turns:]:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        content = (m.content or "")[:300]
        convo_lines.append(f"{role}: {content}")

    prompt = CONTEXTUALIZE_PROMPT.format(
        history="\n".join(convo_lines),
        q=state["question"],
    )
    resp = deps.rewrite_llm.invoke([HumanMessage(prompt)])
    standalone = resp.content.strip().strip('"').strip()
    if not standalone:
        return {}
    return {"question": standalone}
