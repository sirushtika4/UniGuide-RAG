"""Opt-in retrieval against the local production collection and cached MiniLM model.

Run with RUN_MODEL_INTEGRATION=1. This test only reads and queries ChromaDB.
"""

import os

import pytest

from src.retrieval import HandbookRetriever


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_INTEGRATION") != "1",
    reason="set RUN_MODEL_INTEGRATION=1 to run the cached MiniLM retrieval check",
)


def test_cached_minilm_retrieves_from_persistent_handbook() -> None:
    retriever = HandbookRetriever()
    result = retriever.search("How is GPA calculated?", top_k=3)

    assert result["available_records"] == 369
    assert result["retrieved_count"] == 3
    assert all(item["text"].strip() for item in result["results"])
    assert all(item["filename"] and item["page_number"] for item in result["results"])
    assert result["results"] == sorted(
        result["results"], key=lambda item: item["cosine_distance"]
    )
