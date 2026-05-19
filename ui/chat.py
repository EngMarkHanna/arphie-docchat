"""Chat history rendering and new-message handling."""
from __future__ import annotations

import streamlit as st

from .streaming import stream_answer_tokens
from .trace import render_trace


def _md_safe(text: str) -> str:
    """Escape characters that Streamlit's markdown interprets as math/format.

    The big one is ``$`` — ``st.markdown`` treats ``$...$`` as LaTeX, which
    destroys answers that quote dollar amounts. Escape only at render time so
    the stored message (used as LLM history) keeps the originals.
    """
    return text.replace("$", "\\$")


def _render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(_md_safe(msg["content"]))
            if msg["role"] == "assistant":
                render_trace(msg.get("trace"))


def _handle_user_turn(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.trace.clear()
    with st.chat_message("assistant"):
        captured: list[str] = []

        def stream_for_display():
            for tok in stream_answer_tokens(
                st.session_state.agent,
                prompt,
                st.session_state.thread_id,
            ):
                captured.append(tok)
                yield _md_safe(tok)

        try:
            st.write_stream(stream_for_display())
            answer = "".join(captured)
        except Exception as e:
            answer = f"Error: {e}"
            st.error(answer)

        trace_snapshot = st.session_state.trace.snapshot()
        render_trace(trace_snapshot)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "trace": trace_snapshot}
    )


def render_chat() -> None:
    _render_history()

    placeholder = (
        "Ask a question about your documents…"
        if st.session_state.agent
        else "Index documents first (sidebar)."
    )
    prompt = st.chat_input(placeholder, disabled=st.session_state.agent is None)
    if prompt:
        _handle_user_turn(prompt)
