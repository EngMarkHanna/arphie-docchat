"""Compose the final answer from retrieved passages and chat history."""
from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ..deps import AgentDeps
from ..formatting import format_chunks_for_llm
from ..prompts import ANSWER_SYSTEM
from ..state import GraphState


def answer_node(state: GraphState, deps: AgentDeps) -> GraphState:
    chunks = state.get("chunks") or []
    deps.trace.set_final(chunks)

    context = format_chunks_for_llm(chunks)
    history = (state.get("messages") or [])[-deps.settings.history_turns:]

    messages: list[BaseMessage] = [SystemMessage(ANSWER_SYSTEM)]
    messages.extend(history)
    messages.append(
        HumanMessage(f"Passages:\n\n{context}\n\nQuestion: {state['question']}")
    )

    resp = deps.chat_llm.invoke(messages)
    return {"answer": resp.content, "messages": [AIMessage(resp.content)]}
