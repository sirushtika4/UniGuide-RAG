"""Unit tests for paragraph-aware handbook chunking."""

from pathlib import Path

import pytest

from src.chunking import chunk_pages, split_text


def test_basic_text_chunking_and_size_limits() -> None:
    chunks = split_text("Alpha beta. " * 40, chunk_size=80, overlap=10)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 80 for chunk in chunks)


def test_chunk_overlap_is_preserved() -> None:
    chunks = split_text("one two three four five six seven eight nine ten", 18, 5)
    assert len(chunks) > 1
    assert any(set(left.split()) & set(right.split()) for left, right in zip(chunks, chunks[1:]))


def test_empty_and_short_text() -> None:
    assert split_text(" \n ", 20, 3) == []
    assert split_text("short text", 20, 3) == ["short text"]


def test_metadata_preservation_and_deterministic_unique_ids() -> None:
    pages = [{"filename": "handbook.pdf", "page_number": 7, "text": "A paragraph. " * 20}]
    first = chunk_pages(pages, 50, 8)
    second = chunk_pages(pages, 50, 8)
    assert first == second
    assert len({chunk["chunk_id"] for chunk in first}) == len(first)
    assert all(chunk["filename"] == "handbook.pdf" and chunk["page_number"] == 7 for chunk in first)
    assert all(chunk["chunk_index"] == index for index, chunk in enumerate(first))
    assert all(chunk["character_count"] == len(chunk["text"]) for chunk in first)


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (10, -1), (10, 10)])
def test_invalid_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_long_paragraphs_and_text_without_spaces() -> None:
    assert max(map(len, split_text("sentence. " * 100, 100, 15))) <= 100
    chunks = split_text("x" * 250, 80, 10)
    assert chunks and max(map(len, chunks)) <= 80
    assert "".join(chunks[:1]) == "x" * 80

