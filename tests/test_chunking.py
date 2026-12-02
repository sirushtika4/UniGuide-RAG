"""Unit tests for tokenizer-offset based page chunking."""

from pathlib import Path

import pytest

from src.chunking import chunk_pages, split_text


class MockTokenizer:
    """A tiny offset-capable tokenizer: one token per non-whitespace character."""

    is_fast = True

    def __call__(self, text: str, add_special_tokens: bool = True,
                 return_offsets_mapping: bool = False, **_kwargs: object) -> dict[str, object]:
        offsets = [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]
        ids = list(range(len(offsets)))
        if add_special_tokens:
            ids = [101, *ids, 102]
        result: dict[str, object] = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


def test_token_aware_splitting_and_special_tokens() -> None:
    chunks = split_text("abcdefghij klmnopqrst", MockTokenizer(), chunk_size=8,
                        overlap=2, token_limit=10)
    assert chunks
    assert all(count <= 10 for _, count in chunks)
    assert all(count == len(MockTokenizer()(text)["input_ids"]) for text, count in chunks)


def test_token_overlap_and_original_substrings() -> None:
    text = "abcdefghijklmnopqrstuvwx"
    chunks = split_text(text, MockTokenizer(), chunk_size=10, overlap=3, token_limit=12)
    assert len(chunks) > 1
    assert all(part in text for part, _ in chunks)
    assert any(set(a) & set(b) for (a, _), (b, _) in zip(chunks, chunks[1:]))


def test_oversized_long_text_is_split_without_loss() -> None:
    text = "A handbook paragraph. " * 60
    chunks = split_text(text, MockTokenizer(), chunk_size=20, overlap=4, token_limit=22)
    assert all(count <= 22 for _, count in chunks)
    # Removing overlap, chunks together still cover the non-whitespace source characters.
    covered = "".join(part for part, _ in chunks)
    assert all(char in covered for char in set(text) if not char.isspace())


def test_long_text_without_spaces_is_split() -> None:
    chunks = split_text("x" * 100, MockTokenizer(), chunk_size=12, overlap=2, token_limit=14)
    assert len(chunks) > 1
    assert all(len(text) <= 12 and count <= 14 for text, count in chunks)


def test_page_metadata_and_deterministic_ids() -> None:
    pages = [{"filename": "guide.pdf", "page_number": 12, "text": "abc def ghi jkl mno pqr"}]
    first = chunk_pages(pages, MockTokenizer(), 8, 2, 10)
    second = chunk_pages(pages, MockTokenizer(), 8, 2, 10)
    assert first == second
    assert all(item["filename"] == "guide.pdf" and item["page_number"] == 12 for item in first)
    assert all(item["token_count"] <= 10 for item in first)
    assert len({item["chunk_id"] for item in first}) == len(first)


def test_each_chunk_is_original_page_text_and_indexes_are_contiguous() -> None:
    source = "Intro sentence.\n\nSecond paragraph has more words. Third sentence here."
    chunks = chunk_pages([{"filename": "guide.pdf", "page_number": 8, "text": source}],
                         MockTokenizer(), chunk_size=18, overlap=3, token_limit=20)
    assert chunks
    assert all(chunk["text"] in source for chunk in chunks)
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk["token_count"] == len(MockTokenizer()(chunk["text"])["input_ids"])
               for chunk in chunks)


def test_empty_text_and_invalid_parameters() -> None:
    assert split_text("  ", MockTokenizer()) == []
    with pytest.raises(ValueError):
        split_text("text", MockTokenizer(), chunk_size=4, overlap=4)

