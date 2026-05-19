"""Tests for ``parse_rewrites_json``.

The parser is the seam between an unreliable model and a deterministic graph,
so its tolerance for malformed output is a real piece of the contract.
"""
from __future__ import annotations

from rag.parsing import parse_rewrites_json


def test_plain_json_array():
    assert parse_rewrites_json('["a", "b", "c"]') == ["a", "b", "c"]


def test_fenced_json():
    raw = "```json\n[\"x\", \"y\"]\n```"
    assert parse_rewrites_json(raw) == ["x", "y"]


def test_fenced_no_lang_tag():
    raw = "```\n[\"x\"]\n```"
    assert parse_rewrites_json(raw) == ["x"]


def test_malformed_returns_empty():
    assert parse_rewrites_json("not json at all") == []


def test_object_returns_empty():
    """A JSON object (not array) is treated as no rewrites available."""
    assert parse_rewrites_json('{"queries": ["a", "b"]}') == []


def test_mixed_types_filters_to_strings():
    assert parse_rewrites_json('["a", 42, "b", null]') == ["a", "b"]


def test_empty_array():
    assert parse_rewrites_json("[]") == []


def test_whitespace_tolerated():
    assert parse_rewrites_json('   ["a"]   ') == ["a"]
