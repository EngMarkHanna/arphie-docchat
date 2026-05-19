"""DocChat — Streamlit entry point.

Thin assembly file. All UI logic lives in ``ui/``; all retrieval/agent logic
lives in ``rag/``. This file's only job is to wire the page together.
"""
from __future__ import annotations

import os

# Allow duplicate OpenMP runtimes on Windows. FAISS (Intel MKL) and torch
# (LLVM) ship different OMP DLLs; loading both into one process raises
# OMP error #15. Setting this BEFORE any heavy imports is the de facto fix.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st
from dotenv import load_dotenv

from ui.chat import render_chat
from ui.sidebar import render_sidebar
from ui.state import init_session_state

load_dotenv(override=True)

st.set_page_config(page_title="DocChat", layout="wide")
st.title("DocChat — ask questions about your documents")

init_session_state()
render_sidebar()
render_chat()
