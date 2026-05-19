"""Token streaming from the compiled LangGraph using the sync API.

LangGraph's ``stream(..., stream_mode="messages")`` yields ``(message_chunk,
metadata)`` pairs as the answer node's chat model produces tokens. We filter
to just the answer node so internal calls (contextualize, rewrite) don't leak
into the UI.
"""
from __future__ import annotations

from typing import Iterator

from langchain_core.messages import HumanMessage

from rag.graph import ANSWER_NODE


def stream_answer_tokens(graph, question: str, thread_id: str) -> Iterator[str]:
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"question": question, "messages": [HumanMessage(question)]}

    for chunk_msg, metadata in graph.stream(inputs, config=config, stream_mode="messages"):
        if (metadata or {}).get("langgraph_node") != ANSWER_NODE:
            continue
        content = getattr(chunk_msg, "content", "") or ""
        if content:
            yield content
