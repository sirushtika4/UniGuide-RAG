"""Unit tests for read-only handbook semantic retrieval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.retrieval import (
    CollectionConfigurationError,
    CollectionNotFoundError,
    DatabaseNotFoundError,
    EmptyCollectionError,
    HandbookRetriever,
    InvalidQuestionError,
    RetrievalError,
    build_context,
    get_cached_embedding_model,
    identify_table_of_contents_chunks,
    open_handbook_collection,
)
from src.vector_store import COLLECTION_NAME, build_collection, open_database


def _unit(index: int, magnitude: float = 1.0) -> list[float]:
    vector = [0.0] * 384
    vector[index] = magnitude
    return vector


def _payload() -> dict[str, Any]:
    diagonal = [math.sqrt(0.5), math.sqrt(0.5)] + [0.0] * 382
    return {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "vector_dimension": 384,
        "normalized": True,
        "embeddings": [
            {
                "chunk_id": "gpa-exact",
                "filename": "handbook.pdf",
                "page_number": 12,
                "chunk_index": 0,
                "character_count": 20,
                "token_count": 5,
                "text": "Academic Year 2023/2024, 25th Batch 79\nThe GPA is calculated from grades and credits.",
                "embedding": _unit(0),
            },
            {
                "chunk_id": "gpa-near",
                "filename": "handbook.pdf",
                "page_number": 13,
                "chunk_index": 1,
                "character_count": 18,
                "token_count": 4,
                "text": "Grade point average details.",
                "embedding": diagonal,
            },
            {
                "chunk_id": "attendance",
                "filename": "handbook.pdf",
                "page_number": 30,
                "chunk_index": 2,
                "character_count": 17,
                "token_count": 4,
                "text": "Attendance rules apply.",
                "embedding": _unit(1),
            },
        ],
    }


def _database(tmp_path: Path) -> Path:
    data = _payload()
    input_file = tmp_path / "embeddings.json"
    input_file.write_text(json.dumps(data), encoding="utf-8")
    database_dir = tmp_path / "vector_db"
    build_collection(input_file, database_dir)
    return database_dir


class FakeTokenizer:
    model_max_length = 8

    def __call__(self, text: str, **_kwargs: Any) -> dict[str, list[int]]:
        return {"input_ids": list(range(len(text.split()) + 2))}


class FakeModel:
    max_seq_length = 256
    tokenizer: Any = None

    def __init__(self, vector: list[float] | None = None, broken: bool = False) -> None:
        self.vector = vector or _unit(0)
        self.broken = broken
        self.calls: list[dict[str, Any]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.calls.append(kwargs)
        if self.broken:
            raise RuntimeError("mock model failure")
        return [self.vector for _ in texts]


def test_valid_question_retrieval_and_metadata_preservation(tmp_path: Path) -> None:
    retriever = HandbookRetriever(_database(tmp_path), model=FakeModel())
    response = retriever.search("How is GPA calculated?")

    assert response["question"] == "How is GPA calculated?"
    assert response["available_records"] == 3
    assert response["retrieved_count"] == 3
    first = response["results"][0]
    assert first["chunk_id"] == "gpa-exact"
    assert "The GPA is calculated from grades and credits." in first["text"]
    assert (first["filename"], first["page_number"], first["chunk_index"]) == (
        "handbook.pdf", 12, 0
    )
    assert first["pdf_page_number"] == 12
    assert first["printed_page_number"] == 79
    assert response["model_initialization_time_seconds"] == 0.0


@pytest.mark.parametrize(
    "question",
    ["", "   ", "\n\t", "?!...", "q", "asdf", "q asdf", None, 12],
)
def test_empty_or_invalid_questions_are_rejected(tmp_path: Path, question: Any) -> None:
    retriever = HandbookRetriever(_database(tmp_path), model=FakeModel())
    with pytest.raises(InvalidQuestionError):
        retriever.search(question)


def test_query_embedding_is_normalized_and_dimension_is_checked(tmp_path: Path) -> None:
    database = _database(tmp_path)
    model = FakeModel(_unit(0, magnitude=4.0))
    result = HandbookRetriever(database, model=model).search("GPA calculation")
    assert model.calls[0]["normalize_embeddings"] is True
    assert math.isclose(result["results"][0]["cosine_similarity"], 1.0, abs_tol=1e-5)

    bad_model = FakeModel([1.0] * 383)
    with pytest.raises(RetrievalError, match="384 dimensions"):
        HandbookRetriever(database, model=bad_model).search("GPA calculation")


def test_question_token_limit_is_checked_without_truncation(tmp_path: Path) -> None:
    model = FakeModel()
    model.tokenizer = FakeTokenizer()
    model.max_seq_length = 4
    retriever = HandbookRetriever(_database(tmp_path), model=model)
    with pytest.raises(RetrievalError, match="model limit"):
        retriever.search("one two three four")
    assert model.calls == []


def test_ranking_distance_similarity_and_top_k(tmp_path: Path) -> None:
    retriever = HandbookRetriever(_database(tmp_path), model=FakeModel())
    response = retriever.search("GPA?", top_k=2)
    assert [item["chunk_id"] for item in response["results"]] == ["gpa-exact", "gpa-near"]
    assert [item["rank"] for item in response["results"]] == [1, 2]
    assert response["results"][0]["cosine_distance"] == pytest.approx(0.0, abs=1e-5)
    assert response["results"][0]["cosine_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert response["results"][1]["cosine_distance"] == pytest.approx(1 - math.sqrt(0.5), abs=1e-5)
    assert response["results"][1]["cosine_similarity"] == pytest.approx(math.sqrt(0.5), abs=1e-5)


def test_top_k_larger_than_collection_is_limited_and_invalid_top_k_rejected(tmp_path: Path) -> None:
    retriever = HandbookRetriever(_database(tmp_path), model=FakeModel())
    assert retriever.search("GPA", top_k=50)["retrieved_count"] == 3
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="top_k"):
            retriever.search("GPA", top_k=invalid)


def test_minimum_similarity_filter_can_return_no_results(tmp_path: Path) -> None:
    retriever = HandbookRetriever(_database(tmp_path), model=FakeModel(_unit(2)))
    assert retriever.search("unrelated", min_similarity=0.5)["results"] == []
    assert retriever.search("unrelated")["retrieved_count"] == 3
    with pytest.raises(ValueError, match="min_similarity"):
        retriever.search("unrelated", min_similarity=1.1)


def test_minimum_similarity_keeps_only_passing_results_and_reranks(tmp_path: Path) -> None:
    retriever = HandbookRetriever(_database(tmp_path), model=FakeModel())
    result = retriever.search("GPA", top_k=3, min_similarity=0.8)
    assert [item["chunk_id"] for item in result["results"]] == ["gpa-exact"]
    assert result["results"][0]["rank"] == 1


def test_context_preserves_complete_text_and_source_references() -> None:
    long_text = "complete handbook text " * 500
    context = build_context(
        [{"text": long_text, "filename": "guide.pdf", "page_number": 7}]
    )
    assert context.startswith("[Source 1: guide.pdf, PDF page 7; printed handbook page not present in chunk]\n")
    assert long_text in context
    assert len(context) > 10_000
    assert build_context([]) == ""


def test_printed_roman_page_is_distinguished_from_pdf_page(tmp_path: Path) -> None:
    database = _database(tmp_path)
    client = open_database(database)
    collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
    collection.upsert(
        ids=["contents-chunk"],
        documents=["Academic Year 2023/2024, 25th Batch iv\nTable of Contents"],
        metadatas=[{"filename": "handbook.pdf", "page_number": 4, "chunk_index": 0}],
        embeddings=[[math.sqrt(0.99), math.sqrt(0.01)] + [0.0] * 382],
    )
    contents = identify_table_of_contents_chunks(collection)
    assert contents == {"contents-chunk"}

    retriever = HandbookRetriever(database, model=FakeModel())
    default = retriever.search("GPA", top_k=3)
    without_contents = retriever.search("GPA", top_k=3, exclude_table_of_contents=True)
    assert "contents-chunk" in {item["chunk_id"] for item in default["results"]}
    contents_result = next(item for item in default["results"] if item["chunk_id"] == "contents-chunk")
    assert contents_result["pdf_page_number"] == 4
    assert contents_result["printed_page_number"] == "iv"
    assert "contents-chunk" not in {item["chunk_id"] for item in without_contents["results"]}
    assert without_contents["excluded_toc_records"] == 1
    assert all(item["pdf_page_number"] != 4 for item in without_contents["results"])


@pytest.mark.parametrize("command", ["q", "exit", "quit"])
def test_interactive_exit_commands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str) -> None:
    import builtins
    import sys
    import search_handbook

    monkeypatch.setattr(sys, "argv", ["search_handbook.py", "--database", str(_database(tmp_path))])
    monkeypatch.setattr(builtins, "input", lambda _prompt: command)
    assert search_handbook.main() == 0


def test_missing_database_collection_and_empty_collection_are_reported(tmp_path: Path) -> None:
    with pytest.raises(DatabaseNotFoundError):
        open_handbook_collection(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()

    empty_db = tmp_path / "empty-db"
    client = open_database(empty_db)
    with pytest.raises(CollectionNotFoundError):
        open_handbook_collection(empty_db)
    client.create_collection(
        COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimensions": 384,
            "embedding_normalized": True,
        },
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    with pytest.raises(EmptyCollectionError):
        open_handbook_collection(empty_db)


def test_collection_model_configuration_mismatch_is_reported(tmp_path: Path) -> None:
    database = _database(tmp_path)
    client = open_database(database)
    client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": "different-model",
            "embedding_dimensions": 384,
            "embedding_normalized": True,
        },
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    with pytest.raises(CollectionConfigurationError, match="embedding_model"):
        open_handbook_collection(database)

    client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        COLLECTION_NAME,
        metadata={
            "hnsw:space": "l2",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimensions": 384,
            "embedding_normalized": True,
        },
        configuration={"hnsw": {"space": "l2"}},
        embedding_function=None,
    )
    with pytest.raises(CollectionConfigurationError, match="hnsw:space"):
        open_handbook_collection(database)


def test_model_and_database_query_errors_are_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database = _database(tmp_path)
    retriever = HandbookRetriever(database, model=FakeModel(broken=True))
    with pytest.raises(RetrievalError, match="mock model failure"):
        retriever.search("GPA")

    working = HandbookRetriever(database, model=FakeModel())
    monkeypatch.setattr(working.collection, "query", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("db offline")))
    with pytest.raises(RetrievalError, match="db offline"):
        working.search("GPA")


def test_model_is_loaded_once_per_session_and_timing_is_separated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import src.retrieval as retrieval
    import time

    calls: list[str] = []
    model = FakeModel()
    get_cached_embedding_model.cache_clear()
    load_options: list[dict[str, Any]] = []

    def fake_loader(model_name: str, device: str, local_files_only: bool) -> FakeModel:
        time.sleep(0.02)
        calls.append(model_name)
        load_options.append({"device": device, "local_files_only": local_files_only})
        return model

    monkeypatch.setattr(retrieval, "load_embedding_model", fake_loader)
    retriever = HandbookRetriever(_database(tmp_path))
    first = retriever.search("GPA")
    second = retriever.search("CGPA")
    assert calls == ["sentence-transformers/all-MiniLM-L6-v2"]
    assert load_options == [{"device": "cpu", "local_files_only": True}]
    assert first["model_initialization_time_seconds"] >= 0.02
    assert first["embedding_time_seconds"] < first["model_initialization_time_seconds"]
    assert second["model_initialization_time_seconds"] == 0.0
    get_cached_embedding_model.cache_clear()
