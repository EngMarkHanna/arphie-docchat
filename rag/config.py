"""Centralized configuration for the RAG pipeline.

Every tunable parameter lives here. Other modules accept a ``Settings`` instance
through dependency injection rather than reading module-level constants, which
keeps the knobs discoverable, overridable in tests, and free of cross-module
coupling.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Settings:
    # ---- ingest --------------------------------------------------------------
    chunk_size: int = 700
    chunk_overlap: int = 100
    embed_model: str = "text-embedding-3-small"

    # ---- retrieval -----------------------------------------------------------
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    fetch_k: int = 20
    """How many candidates FAISS returns before reranking."""
    return_k: int = 5
    """Default top-k after reranking when no caller-specified k is given."""
    min_per_source_cap: int = 2
    """Floor for the auto-computed per-source cap during multi-doc retrieval."""

    # ---- agent / graph -------------------------------------------------------
    chat_model: str = "gpt-5.4"
    max_tokens: int = 10_000
    weak_score: float = 0.35
    """Cross-encoder logit threshold below which the rewrite branch fires."""
    final_k: int = 8
    """Top-k chunks passed to the answer model after merge/rerank."""
    num_rewrites: int = 3
    history_turns: int = 6

    def with_overrides(self, **kwargs: object) -> "Settings":
        """Return a new Settings with the given fields replaced."""
        return replace(self, **kwargs)


def settings_from_env() -> Settings:
    """Build a Settings instance, allowing env vars to override defaults.

    Only a few knobs are exposed through env, since the rest are rarely changed
    in practice. Add more here as needed.
    """
    base = Settings()
    overrides: dict[str, object] = {}
    if v := os.getenv("DOCCHAT_CHAT_MODEL"):
        overrides["chat_model"] = v
    if v := os.getenv("DOCCHAT_EMBED_MODEL"):
        overrides["embed_model"] = v
    if v := os.getenv("DOCCHAT_WEAK_SCORE"):
        try:
            overrides["weak_score"] = float(v)
        except ValueError:
            pass
    return base.with_overrides(**overrides) if overrides else base
