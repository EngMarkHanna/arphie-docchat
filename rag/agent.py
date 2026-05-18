"""Deterministic RAG graph (LangGraph StateGraph) with MemorySaver + streaming.

Flow:
    contextualize (resolve pronouns vs. chat history if any)
            │
            ▼
    retrieve(standalone) ──► strong? ──yes──► answer
                                  │
                                  no
                                  ▼
                          rewrite (LLM → 3 variants)
                                  ▼
                      retrieve_many (one rerank per variant)
                                  ▼
                    merge: union chunks across all queries,
                    keep top-K by cross-encoder rerank score
                                  ▼
                                answer

Checkpointing:
- MemorySaver holds graph state per thread_id, so a chat session keeps its
  message history. The answer node sees prior turns and can resolve followups
  like "what about that other project?" — at least for the LLM call. Retrieval
  still uses the literal current question (see README limitations).

Streaming:
- The compiled graph is consumed via .astream_events(version="v2") in app.py.
  Events from the `answer` node's chat model are forwarded to the UI;
  rewrite-node tokens are deliberately suppressed (internal step, not for user).
"""
from __future__ import annotations

import json
from typing import Annotated, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from .retriever import RetrievalTrace, RetrievedChunk, cap_by_source, format_chunks_for_llm, search

CHAT_MODEL = "gpt-5.4"
MAX_TOKENS = 10_000
WEAK_SCORE = 0.35  # cross-encoder logit below which we trigger rewrite
FINAL_K = 8
NUM_REWRITES = 3
HISTORY_TURNS = 6  # how many prior messages used by contextualizer + answerer


CONTEXTUALIZE_PROMPT = """Given a chat history and a follow-up user question, rewrite \
the follow-up as a standalone question that can be understood without the chat history. \
Resolve pronouns and references ("that one", "the second project", "it") using the \
history. If the question is already standalone, return it unchanged. Return ONLY the \
rewritten question, with no prose, no quotes, no prefix.

Chat history:
{history}

Follow-up question: {q}

Standalone question:"""

REWRITE_PROMPT = """Rewrite the user's question into {n} alternative search queries to \
improve document retrieval. Produce diverse variants: one broader, one narrower, one \
using synonyms/alternate terminology. Return ONLY a JSON array of {n} strings, no prose.

Original question: {q}"""

ANSWER_SYSTEM = """You answer questions about the user's personal documents.

Rules:
- Use ONLY the passages provided. Do not use outside knowledge.
- Cite sources inline like [filename p.N #cID] right after each claim that uses them.
- Quote directly for facts (names, dates, numbers, exact wording).
- Be thorough: cover the relevant detail from the passages. If multiple passages \
bear on the question, synthesize them. Prefer a full paragraph (or several) over a \
one-liner when the passages support it.
- Do not pad with restatements or boilerplate. Length should match the depth \
actually available in the passages.
- Prior chat turns are provided for context (e.g. resolving "that one", "the second"),\
 but the answer must still come from the passages.

When the passages do NOT contain the answer:
- Do not invent facts and do not fall back on outside knowledge.
- Reply with a short, specific refusal that includes:
    1. What the user asked about (name the topic in their own terms).
    2. That your indexed documents don't cover it.
    3. If the retrieved passages are about an adjacent or related topic, say so \
briefly and cite them — this helps the user judge whether the right document is \
indexed or whether to rephrase.
- Suggested shape: "I don't have anything in your indexed documents about <topic>. \
The closest material I found is about <adjacent thing> in <filename>, but it doesn't \
address <topic>. You may need to add the relevant document or rephrase."
- If literally nothing relevant was retrieved, say so plainly without inventing \
an adjacent topic."""


class GraphState(TypedDict, total=False):
    question: str
    messages: Annotated[list[BaseMessage], add_messages]
    chunks: list[RetrievedChunk]
    top_score: float
    answer: str


def _dedup_top_k(all_chunks: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
    best: dict[int, RetrievedChunk] = {}
    for c in all_chunks:
        existing = best.get(c.chunk_id)
        if existing is None or c.score > existing.score:
            best[c.chunk_id] = c
    sorted_chunks = sorted(best.values(), key=lambda c: c.score, reverse=True)
    # Per-source cap (auto-computed): on multi-doc questions the merged pool
    # often skews to one source; this forces balanced coverage when multiple
    # sources are present, and is a no-op when only one source is relevant.
    return cap_by_source(sorted_chunks, k)


def _parse_rewrites(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if "\n" in raw:
            first, rest = raw.split("\n", 1)
            if first.lower().startswith("json"):
                raw = rest
        raw = raw.rstrip("`").strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if isinstance(x, str)]
    except Exception:
        pass
    return []


def build_agent(vectorstore: FAISS, trace: RetrievalTrace):
    # GPT-5.x reasoning models reject non-default temperature, so we omit it.
    llm = ChatOpenAI(model=CHAT_MODEL, max_tokens=MAX_TOKENS)
    rewrite_llm = ChatOpenAI(model=CHAT_MODEL, max_tokens=500)

    def contextualize_node(state: GraphState) -> GraphState:
        """If there's prior chat history, rewrite the current question as standalone.

        Without this, retrieval on a followup like "what about the other project?"
        searches the literal pronouns and gets garbage. We use the last few turns
        to resolve references before any retrieval happens.
        """
        history = state.get("messages") or []
        prior = [m for m in history[:-1] if isinstance(m, (HumanMessage, AIMessage))]
        if not prior:
            return {}

        convo_lines = []
        for m in prior[-HISTORY_TURNS:]:
            role = "User" if isinstance(m, HumanMessage) else "Assistant"
            content = (m.content or "")[:300]
            convo_lines.append(f"{role}: {content}")

        prompt = CONTEXTUALIZE_PROMPT.format(
            history="\n".join(convo_lines),
            q=state["question"],
        )
        resp = rewrite_llm.invoke([HumanMessage(prompt)])
        standalone = resp.content.strip().strip('"').strip()
        if not standalone:
            return {}
        return {"question": standalone}

    def retrieve_node(state: GraphState) -> GraphState:
        q = state["question"]
        chunks = search(vectorstore, q, k=FINAL_K)
        trace.add(q, chunks)
        top = chunks[0].score if chunks else float("-inf")
        return {"chunks": chunks, "top_score": top}

    def should_rewrite(state: GraphState) -> str:
        return "rewrite" if state.get("top_score", float("-inf")) < WEAK_SCORE else "answer"

    def rewrite_node(state: GraphState) -> GraphState:
        resp = rewrite_llm.invoke(
            [HumanMessage(REWRITE_PROMPT.format(n=NUM_REWRITES, q=state["question"]))]
        )
        variants = _parse_rewrites(resp.content)[:NUM_REWRITES]

        merged = list(state.get("chunks") or [])
        for v in variants:
            results = search(vectorstore, v, k=FINAL_K)
            trace.add(v, results)
            merged.extend(results)

        top_chunks = _dedup_top_k(merged, FINAL_K)
        top = top_chunks[0].score if top_chunks else float("-inf")
        return {"chunks": top_chunks, "top_score": top}

    def answer_node(state: GraphState) -> GraphState:
        chunks = state.get("chunks") or []
        trace.set_final_chunks(chunks)
        context = format_chunks_for_llm(chunks)
        history = (state.get("messages") or [])[-HISTORY_TURNS:]

        messages: list[BaseMessage] = [SystemMessage(ANSWER_SYSTEM)]
        messages.extend(history)
        messages.append(HumanMessage(f"Passages:\n\n{context}\n\nQuestion: {state['question']}"))

        resp = llm.invoke(messages)
        return {
            "answer": resp.content,
            "messages": [AIMessage(resp.content)],
        }

    g = StateGraph(GraphState)
    g.add_node("contextualize", contextualize_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("compose_answer", answer_node)
    g.set_entry_point("contextualize")
    g.add_edge("contextualize", "retrieve")
    g.add_conditional_edges(
        "retrieve", should_rewrite, {"rewrite": "rewrite", "answer": "compose_answer"}
    )
    g.add_edge("rewrite", "compose_answer")
    g.add_edge("compose_answer", END)

    checkpointer = MemorySaver()
    return g.compile(checkpointer=checkpointer)


def run_agent(graph, question: str, thread_id: str) -> str:
    """Non-streaming entrypoint (used by tests / fallback)."""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"question": question, "messages": [HumanMessage(question)]},
        config=config,
    )
    return result.get("answer", "(no answer produced)")
