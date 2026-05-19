"""Format retrieved chunks for inclusion in the answer prompt."""
from __future__ import annotations

from .models import RetrievedChunk

NO_RESULTS_MARKER = "NO_RESULTS"


def format_chunks_for_llm(chunks: list[RetrievedChunk]) -> str:
    """Render chunks as a delimited block the answer model can reason over.

    The format is deliberately simple: a citation header, the score (so the
    model can downweight weak hits if it chooses), then the text, separated by
    a horizontal rule. ``NO_RESULTS`` is returned for an empty list so the
    answer prompt has something concrete to refuse against.
    """
    if not chunks:
        return NO_RESULTS_MARKER
    parts = []
    for c in chunks:
        parts.append(f"[{c.location()} | score={c.score:.2f}]\n{c.text}")
    return "\n\n---\n\n".join(parts)
