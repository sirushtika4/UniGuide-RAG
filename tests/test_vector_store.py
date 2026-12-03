"""Isolated unit and persistence tests for the local ChromaDB vector store."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.vector_store import (
    COLLECTION_NAME,
    IncompatibleCollectionError,
    InputValidationError,
    build_collection,
    load_embeddings,
)


def sample_payload() -> dict:
    vector = [1.0] + [0.0] * 383
    return {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "vector_dimension": 384,
        "normalized": True,
        "embeddings": [
            {
                "chunk_id": "sample-one",
                "filename": "handbook.pdf",
                "page_number": 3,
                "chunk_index": 2,
                "character_count": 17,
                "token_count": 4,
                "text": "Sample handbook text.",
                "embedding": vector,
            },
            {
                "chunk_id": "sample-two",
                "filename": "handbook.pdf",
                "page_number": 4,
                "chunk_index": 0,
                "character_count": 16,
                "token_count": 3,
                "text": "Another sample text.",
                "embedding": [0.0, 1.0] + [0.0] * 382,
            },
        ],
    }


def write_payload(path: Path, payload: dict | str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = sample_payload() if payload is None else payload
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    return path


def test_database_collection_creation_metadata_and_text(tmp_path: Path) -> None:
    input_file = write_payload(tmp_path / "input.json")
    _, collection, counts = build_collection(input_file, tmp_path / "db")

    assert collection.name == COLLECTION_NAME
    assert counts == {"before": 0, "input": 2, "upserted": 2, "after": 2}
    stored = collection.get(ids=["sample-one"], include=["documents", "metadatas"])
    assert stored["documents"] == ["Sample handbook text."]
    assert stored["metadatas"][0] == {
        "filename": "handbook.pdf", "page_number": 3, "chunk_index": 2,
        "character_count": 17, "token_count": 4,
    }
    assert collection.metadata["hnsw:space"] == "cosine"
    assert collection.metadata["embedding_model"] == sample_payload()["model_name"]
    assert collection.metadata["embedding_dimensions"] == 384


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda p: p["embeddings"][0].update(embedding=[1.0]), "exactly 384"),
        (lambda p: p["embeddings"][0]["embedding"].__setitem__(0, float("nan")), "finite number"),
        (lambda p: p["embeddings"][1].update(chunk_id="sample-one"), "Duplicate chunk ID"),
        (lambda p: p["embeddings"][0].update(page_number="three"), "invalid metadata"),
        (lambda p: p["embeddings"][0].update(text="   "), "non-empty string"),
    ],
)
def test_invalid_input_is_rejected_before_database_creation(
    tmp_path: Path, mutate, message: str
) -> None:
    payload = sample_payload()
    mutate(payload)
    input_file = write_payload(tmp_path / "input.json", payload)
    with pytest.raises(InputValidationError, match=message):
        build_collection(input_file, tmp_path / "db")
    assert not (tmp_path / "db").exists()


def test_missing_input_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_embeddings(tmp_path / "missing.json")


def test_invalid_json(tmp_path: Path) -> None:
    input_file = write_payload(tmp_path / "bad.json", "{not valid")
    with pytest.raises(InputValidationError, match="Invalid JSON"):
        load_embeddings(input_file)


def test_idempotent_insertion_and_stale_record_detection(tmp_path: Path) -> None:
    input_file = write_payload(tmp_path / "input.json")
    db = tmp_path / "db"
    _, collection, first = build_collection(input_file, db)
    _, collection, second = build_collection(input_file, db)
    assert first["after"] == second["after"] == 2
    assert second["before"] == 2
    collection.upsert(ids=["obsolete-id"], documents=["Old data"], embeddings=[[1.0] + [0.0] * 383])
    with pytest.raises(IncompatibleCollectionError, match="stale record ID"):
        build_collection(input_file, db)


def test_collection_configuration_validation_and_explicit_rebuild(tmp_path: Path) -> None:
    input_file = write_payload(tmp_path / "input.json")
    db = tmp_path / "db"
    client, _, _ = build_collection(input_file, db)
    client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": "different-model",
            "embedding_dimensions": 384,
            "embedding_normalized": True,
            "normalization": "L2 unit vectors; validated within 1e-3",
        },
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    with pytest.raises(IncompatibleCollectionError, match="embedding_model"):
        build_collection(input_file, db)
    with pytest.raises(IncompatibleCollectionError, match="authorization"):
        build_collection(input_file, db, rebuild=True)
    _, rebuilt, counts = build_collection(input_file, db, rebuild=True, allow_rebuild=True)
    assert counts["after"] == 2
    assert rebuilt.metadata["embedding_model"] == sample_payload()["model_name"]


def test_database_persists_after_reopening_in_another_process(tmp_path: Path) -> None:
    input_file = write_payload(tmp_path / "input.json")
    db = tmp_path / "persistent-db"
    build_collection(input_file, db)
    code = (
        "from pathlib import Path; from src.vector_store import open_database; "
        f"c=open_database(Path({str(db)!r})).get_collection({COLLECTION_NAME!r}); "
        "print(c.count()); print(c.get(ids=['sample-one'], include=['documents'])['documents'][0])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        env=os.environ.copy(),
    )
    assert result.stdout.splitlines() == ["2", "Sample handbook text."]


def test_vector_query_returns_identical_vector_with_near_zero_distance(tmp_path: Path) -> None:
    input_file = write_payload(tmp_path / "input.json")
    _, collection, _ = build_collection(input_file, tmp_path / "db")
    vector = sample_payload()["embeddings"][0]["embedding"]
    result = collection.query(
        query_embeddings=[vector], n_results=2, include=["embeddings", "distances"]
    )
    assert "sample-one" in result["ids"][0]
    index = result["ids"][0].index("sample-one")
    assert result["distances"][0][index] == pytest.approx(0.0, abs=1e-5)
    assert result["embeddings"][0][index].tolist() == pytest.approx(vector, abs=1e-6)
