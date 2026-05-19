"""Tests for loaders and the registry dispatch.

The PDF loader is exercised lightly (it depends on real PDF bytes); the focus
here is the contract: empty/unsupported inputs raise ``ValueError`` so the
ingest pipeline records them as skipped rather than aborting.
"""
from __future__ import annotations

import pytest

from rag.loaders import LoaderRegistry, PdfLoader, TextLoader, default_registry


# ---- TextLoader ---------------------------------------------------------------

def test_text_loader_utf8():
    loader = TextLoader()
    docs = loader.load("hello.txt", b"hello world")
    assert len(docs) == 1
    assert docs[0].page_content == "hello world"
    assert docs[0].metadata == {"source": "hello.txt"}


def test_text_loader_non_utf8_falls_back_to_replacement():
    loader = TextLoader()
    # \xff is not a valid UTF-8 start byte
    docs = loader.load("weird.txt", b"hello \xff world")
    assert len(docs) == 1
    assert "hello" in docs[0].page_content and "world" in docs[0].page_content


def test_text_loader_empty_raises():
    loader = TextLoader()
    with pytest.raises(ValueError, match="empty file"):
        loader.load("empty.txt", b"")


def test_text_loader_whitespace_only_raises():
    loader = TextLoader()
    with pytest.raises(ValueError, match="empty file"):
        loader.load("ws.txt", b"   \n\n\t  ")


# ---- PdfLoader ---------------------------------------------------------------

def test_pdf_loader_unreadable_raises():
    loader = PdfLoader()
    with pytest.raises(ValueError, match="unreadable pdf"):
        loader.load("not.pdf", b"this is not a pdf")


# ---- Registry dispatch -------------------------------------------------------

def test_default_registry_supports_expected_extensions():
    registry = default_registry()
    assert ".pdf" in registry.supported_extensions
    assert ".md" in registry.supported_extensions
    assert ".markdown" in registry.supported_extensions
    assert ".txt" in registry.supported_extensions


def test_registry_dispatches_by_extension():
    registry = default_registry()
    docs = registry.load("notes.md", b"# Heading\n\nbody")
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "notes.md"


def test_registry_unknown_extension_raises():
    registry = default_registry()
    with pytest.raises(ValueError, match="unsupported extension"):
        registry.load("photo.jpg", b"\x89PNG")


def test_registry_extension_case_insensitive():
    registry = default_registry()
    docs = registry.load("UPPER.MD", b"hello")
    assert len(docs) == 1


def test_custom_registry_only_has_listed_loaders():
    registry = LoaderRegistry([TextLoader()])
    assert ".pdf" not in registry.supported_extensions
    with pytest.raises(ValueError, match="unsupported extension"):
        registry.load("a.pdf", b"%PDF-1.4")
