"""Streamlit session-state initialization.

Centralizes every key the rest of the UI reads/writes. Anything not listed
here that the UI accesses via ``st.session_state.foo`` is a bug.
"""
from __future__ import annotations

import uuid

import streamlit as st

from rag import RetrievalTrace


def init_session_state() -> None:
    defaults: dict[str, object] = {
        "messages": [],
        "ingest": None,
        "agent": None,
        "trace": RetrievalTrace(),
        "thread_id": str(uuid.uuid4()),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())
