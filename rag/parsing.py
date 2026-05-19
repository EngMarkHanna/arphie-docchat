"""Parsing helpers for LLM string outputs.

The model occasionally wraps JSON in ```json fences or prefixes/suffixes prose.
``parse_rewrites_json`` is intentionally tolerant: bad output yields an empty
list instead of an exception, so the agent can fall back to the original query.
"""
from __future__ import annotations

import json


def parse_rewrites_json(raw: str) -> list[str]:
    """Parse a model reply expected to be a JSON array of strings.

    Tolerates ```json fences and surrounding prose. Returns an empty list on
    any parse failure — callers should treat that as "no rewrites available"
    rather than as an error.
    """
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
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x) for x in parsed if isinstance(x, str)]
