"""Sidebar: file uploader, build/extend-index button, indexed-files summary."""
from __future__ import annotations

import os
import uuid

import streamlit as st

from rag import build_agent, build_index, default_registry, extend_index


def _supported_upload_types() -> list[str]:
    return [ext.lstrip(".") for ext in default_registry().supported_extensions]


def _warn_about_duplicates(uploaded) -> None:
    if not uploaded or st.session_state.ingest is None:
        return
    already = set(st.session_state.ingest.files_indexed)
    dupes = [f.name for f in uploaded if f.name in already]
    if dupes:
        st.warning(
            "Already indexed — will be skipped:\n"
            + "\n".join(f"- {n}" for n in dupes)
        )


def _handle_index_click(uploaded) -> None:
    has_index = st.session_state.ingest is not None
    with st.spinner("Loading, chunking, embedding…"):
        try:
            payload = [(f.name, f.read()) for f in uploaded]
            if has_index:
                _extend(payload)
            else:
                _build(payload)
        except Exception as e:
            st.error(f"Indexing failed: {e}")


def _extend(payload: list[tuple[str, bytes]]) -> None:
    ing = st.session_state.ingest
    before_files = len(ing.files_indexed)
    before_chunks = ing.chunk_count
    extend_index(ing, payload)
    added_files = len(ing.files_indexed) - before_files
    added_chunks = ing.chunk_count - before_chunks
    if added_files:
        st.toast(f"Added {added_files} file(s) · {added_chunks} new chunks")
    else:
        st.toast("Nothing new — all uploaded files already indexed")


def _build(payload: list[tuple[str, bytes]]) -> None:
    result = build_index(payload)
    st.session_state.ingest = result
    st.session_state.agent = build_agent(result.vectorstore, st.session_state.trace)
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())


def _render_index_summary() -> None:
    ing = st.session_state.ingest
    if ing is None:
        return
    st.success(f"Indexed {len(ing.files_indexed)} files · {ing.chunk_count} chunks")
    with st.expander("Files indexed", expanded=False):
        for f in ing.files_indexed:
            st.write(f"- {f}")
    if ing.files_skipped:
        with st.expander(f"Skipped ({len(ing.files_skipped)})", expanded=True):
            for name, reason in ing.files_skipped:
                st.write(f"- **{name}** — {reason}")


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Documents")
        if not os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY not set. Put it in .env and restart.")

        uploaded = st.file_uploader(
            "Upload .md / .txt / .pdf",
            accept_multiple_files=True,
            type=_supported_upload_types(),
        )

        has_index = st.session_state.ingest is not None
        btn_label = "Add to index" if has_index else "Build index"

        _warn_about_duplicates(uploaded)
        if st.button(btn_label, disabled=not uploaded):
            _handle_index_click(uploaded)

        _render_index_summary()

        st.divider()
        st.caption(f"session: `{st.session_state.thread_id[:8]}`")
        if st.button("New chat (reset memory)"):
            from .state import reset_chat
            reset_chat()
            st.rerun()
