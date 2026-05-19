"""Shared graph-state schema, kept out of the node modules to avoid cycles."""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from .models import RetrievedChunk


class GraphState(TypedDict, total=False):
    question: str
    messages: Annotated[list[BaseMessage], add_messages]
    chunks: list[RetrievedChunk]
    top_score: float
    answer: str
