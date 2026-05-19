"""DocChat retrieval-augmented question-answering package.

Public API:

* ``build_index`` / ``extend_index`` — turn raw files into a FAISS index.
* ``build_agent`` — compile the LangGraph agent over an indexed vectorstore.
* ``RetrievalTrace`` — per-request record of what was retrieved, what was sent.
* ``Settings`` — single source of truth for all tunable parameters.
"""
from .config import Settings, settings_from_env
from .graph import build_agent
from .ingest import build_index, extend_index
from .loaders import default_registry
from .models import IngestResult, RetrievedChunk
from .trace import RetrievalTrace, TraceCall

__all__ = [
    "IngestResult",
    "RetrievalTrace",
    "RetrievedChunk",
    "Settings",
    "TraceCall",
    "build_agent",
    "build_index",
    "default_registry",
    "extend_index",
    "settings_from_env",
]
