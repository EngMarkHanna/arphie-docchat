"""Render the green/red retrieval trace under each assistant answer.

Green = chunk was sent to the answer model. Red = retrieved but dropped from
the final context. The visual encoding mirrors how a reviewer thinks about
the trace: which evidence did the model actually see?
"""
from __future__ import annotations

from html import escape

import streamlit as st

from rag import RetrievalTrace

# Colors are kept here so they can be swapped without touching layout logic.
_GREEN = ("#dcfce7", "#86efac", "#166534")  # bg, border, text
_RED = ("#fee2e2", "#fecaca", "#991b1b")

_LEGEND = """
<div style="display:flex; gap:0.75rem; align-items:center; margin-bottom:0.75rem; flex-wrap:wrap;">
  <span style="background:#dcfce7; color:#166534; border:1px solid #86efac; border-radius:6px; padding:0.15rem 0.45rem; font-size:0.8rem;">Sent to model</span>
  <span style="background:#fee2e2; color:#991b1b; border:1px solid #fecaca; border-radius:6px; padding:0.15rem 0.45rem; font-size:0.8rem;">Dropped from final context</span>
</div>
"""


def _chunk_card_html(loc: str, status: str, score: float, sent: bool) -> str:
    bg, border, text_color = _GREEN if sent else _RED
    return (
        f'<div style="background:{bg}; border:1px solid {border}; '
        f'border-radius:6px; padding:0.35rem 0.5rem; margin:0.35rem 0 0.15rem;">'
        f"<code>{escape(loc)}</code>"
        f'<span style="color:{text_color}; font-weight:700;"> · {status}</span>'
        f" · score <strong>{score:.2f}</strong>"
        "</div>"
    )


def render_trace(trace: RetrievalTrace | None) -> None:
    """Render an expandable trace from a ``RetrievalTrace`` snapshot."""
    if trace is None or not trace.calls:
        return

    label = (
        f"Retrieval trace ({len(trace.calls)} "
        f"{'queries' if len(trace.calls) != 1 else 'query'})"
    )
    with st.expander(label):
        st.markdown(_LEGEND, unsafe_allow_html=True)
        for i, call in enumerate(trace.calls, 1):
            tag = " (rewrite)" if i > 1 else ""
            st.markdown(f"**Query {i}{tag}** — `{call.query}`")
            if not call.results:
                st.caption("no results")
                continue
            for chunk in call.results:
                sent = trace.was_sent(chunk)
                status = "Sent to model" if sent else "Dropped"
                cols = st.columns([5, 1])
                with cols[0]:
                    st.markdown(
                        _chunk_card_html(chunk.location(), status, chunk.score, sent),
                        unsafe_allow_html=True,
                    )
                with cols[1]:
                    with st.popover("full chunk", use_container_width=True):
                        st.caption(
                            f"{chunk.location()} · {status} · score {chunk.score:.2f} · "
                            f"{len(chunk.text)} chars"
                        )
                        st.text(chunk.text)
                snippet = chunk.text[:400] + ("…" if len(chunk.text) > 400 else "")
                st.caption(snippet)
            st.divider()
