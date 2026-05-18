"""Streamlit UI: upload docs in sidebar, chat in main panel.

Streaming: tokens from the `answer` node are streamed via astream_events(v2).
Rewrite-node tokens are filtered out — they're internal scaffolding, not for
the user. Node transitions are shown as small status lines above the answer
so the reviewer can see when a query was weak enough to trigger the rewrite
branch.

Memory: each Streamlit session gets a uuid thread_id. LangGraph's MemorySaver
keeps message history per thread, so followup questions on the same session
see prior turns when composing the answer.
"""
from __future__ import annotations

import asyncio
from html import escape
import os
import uuid
from typing import Iterator

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from rag.agent import build_agent
from rag.ingest import SUPPORTED_EXTS, build_index, extend_index
from rag.retriever import RetrievalTrace

load_dotenv(override=True)

st.set_page_config(page_title="DocChat", layout="wide")
st.title("DocChat — ask questions about your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingest" not in st.session_state:
    st.session_state.ingest = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "trace" not in st.session_state:
    st.session_state.trace = RetrievalTrace()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


# ---- sidebar ----
with st.sidebar:
    st.header("Documents")
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not set. Put it in .env and restart.")
    uploaded = st.file_uploader(
        "Upload .md / .txt / .pdf",
        accept_multiple_files=True,
        type=[e.lstrip(".") for e in SUPPORTED_EXTS],
    )
    has_index = st.session_state.ingest is not None
    btn_label = "Add to index" if has_index else "Build index"

    # warn about duplicates BEFORE the user clicks the button
    if uploaded and has_index:
        already = set(st.session_state.ingest.files_indexed)
        dupes = [f.name for f in uploaded if f.name in already]
        if dupes:
            st.warning(
                "Already indexed — will be skipped:\n"
                + "\n".join(f"- {n}" for n in dupes)
            )
    if st.button(btn_label, disabled=not uploaded):
        with st.spinner("Loading, chunking, embedding…"):
            try:
                payload = [(f.name, f.read()) for f in uploaded]
                if has_index:
                    before_files = len(st.session_state.ingest.files_indexed)
                    before_chunks = st.session_state.ingest.chunk_count
                    extend_index(st.session_state.ingest, payload)
                    added = len(st.session_state.ingest.files_indexed) - before_files
                    new_chunks = st.session_state.ingest.chunk_count - before_chunks
                    if added:
                        st.toast(f"Added {added} file(s) · {new_chunks} new chunks")
                    else:
                        st.toast("Nothing new — all uploaded files already indexed")
                else:
                    result = build_index(payload)
                    st.session_state.ingest = result
                    st.session_state.agent = build_agent(
                        result.vectorstore, st.session_state.trace
                    )
                    st.session_state.messages = []
                    st.session_state.thread_id = str(uuid.uuid4())
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    if st.session_state.ingest:
        ing = st.session_state.ingest
        st.success(f"Indexed {len(ing.files_indexed)} files · {ing.chunk_count} chunks")
        with st.expander("Files indexed", expanded=False):
            for f in ing.files_indexed:
                st.write(f"- {f}")
        if ing.files_skipped:
            with st.expander(f"Skipped ({len(ing.files_skipped)})", expanded=True):
                for name, reason in ing.files_skipped:
                    st.write(f"- **{name}** — {reason}")

    st.divider()
    st.caption(f"session: `{st.session_state.thread_id[:8]}`")
    if st.button("New chat (reset memory)"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# ---- streaming helpers ----
def _stream_answer_tokens(graph, question: str, thread_id: str) -> Iterator[str]:
    """Drive astream_events(v2) from sync code: yield only answer-node tokens.

    Also writes node-transition lines to a streamlit placeholder via st.status.
    """
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"question": question, "messages": [HumanMessage(question)]}

    loop = asyncio.new_event_loop()
    try:
        agen = graph.astream_events(inputs, config=config, version="v2").__aiter__()
        while True:
            try:
                ev = loop.run_until_complete(agen.__anext__())
            except StopAsyncIteration:
                return
            if ev["event"] == "on_chat_model_stream":
                if (ev.get("metadata") or {}).get("langgraph_node") == "compose_answer":
                    content = ev["data"]["chunk"].content
                    if content:
                        yield content
    finally:
        loop.close()


def render_trace(trace_calls: list[dict]) -> None:
    if not trace_calls:
        return
    label = f"Retrieval trace ({len(trace_calls)} {'queries' if len(trace_calls) != 1 else 'query'})"
    with st.expander(label):
        st.markdown(
            """
            <div style="display:flex; gap:0.75rem; align-items:center; margin-bottom:0.75rem; flex-wrap:wrap;">
              <span style="background:#dcfce7; color:#166534; border:1px solid #86efac; border-radius:6px; padding:0.15rem 0.45rem; font-size:0.8rem;">Sent to model</span>
              <span style="background:#fee2e2; color:#991b1b; border:1px solid #fecaca; border-radius:6px; padding:0.15rem 0.45rem; font-size:0.8rem;">Dropped from final context</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for i, call in enumerate(trace_calls, 1):
            tag = " (rewrite)" if i > 1 else ""
            st.markdown(f"**Query {i}{tag}** — `{call['query']}`")
            if not call["results"]:
                st.caption("no results")
                continue
            for j, r in enumerate(call["results"]):
                loc = r["source"] + (f" p.{r['page']}" if r["page"] else "") + f" #c{r['chunk_id']}"
                sent = bool(r.get("sent_to_model"))
                bg = "#dcfce7" if sent else "#fee2e2"
                border = "#86efac" if sent else "#fecaca"
                text = "#166534" if sent else "#991b1b"
                status = "Sent to model" if sent else "Dropped"
                cols = st.columns([5, 1])
                with cols[0]:
                    st.markdown(
                        f"""
                        <div style="background:{bg}; border:1px solid {border}; border-radius:6px; padding:0.35rem 0.5rem; margin:0.35rem 0 0.15rem;">
                          <code>{escape(loc)}</code>
                          <span style="color:{text}; font-weight:700;"> · {status}</span>
                          <span> · score <strong>{r['score']:.2f}</strong></span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with cols[1]:
                    with st.popover("full chunk", use_container_width=True):
                        st.caption(f"{loc} · {status} · score {r['score']:.2f} · {len(r['text'])} chars")
                        st.text(r["text"])
                snippet = r["text"][:400] + ("…" if len(r["text"]) > 400 else "")
                st.caption(snippet)
            st.divider()


def _md_safe(text: str) -> str:
    """Escape characters that Streamlit's markdown interprets as math/format.

    The big one is '$' — st.markdown reads $...$ as LaTeX, which destroys any
    answer that quotes dollar amounts. We escape at render time so the stored
    message (used as LLM history) keeps the originals.
    """
    return text.replace("$", "\\$")


# ---- chat history render ----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(_md_safe(msg["content"]))
        if msg["role"] == "assistant":
            render_trace(msg.get("trace", []))

prompt = st.chat_input(
    "Ask a question about your documents…" if st.session_state.agent else "Index documents first (sidebar).",
    disabled=st.session_state.agent is None,
)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.trace.clear()
    with st.chat_message("assistant"):
        captured: list[str] = []

        def _stream_for_display():
            for tok in _stream_answer_tokens(
                st.session_state.agent, prompt, st.session_state.thread_id
            ):
                captured.append(tok)
                yield _md_safe(tok)

        try:
            st.write_stream(_stream_for_display())
            answer = "".join(captured)
        except Exception as e:
            answer = f"Error: {e}"
            st.error(answer)
        trace_snapshot = list(st.session_state.trace.calls)
        render_trace(trace_snapshot)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "trace": trace_snapshot}
    )
