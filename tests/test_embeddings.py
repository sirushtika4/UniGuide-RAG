"""Offline unit tests for local embedding generation."""

import json
import math
from pathlib import Path

import pytest

from src.embeddings import (EmbeddingError, embed_question, generate_embeddings,
                            load_chunks, validate_token_limits)


class FakeTokenizer:
    model_max_length = 4

    def __call__(self, text: str, **_kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": list(range(len(text.split())))}


class FakeModel:
    max_seq_length = 100
    tokenizer = FakeTokenizer()

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int]] = []

    def encode(self, texts: list[str], batch_size: int = 32, **_kwargs: object) -> list[list[float]]:
        self.calls.append((texts, batch_size))
        return [[1.0] + [0.0] * 383 for _ in texts]


def _input(tmp_path: Path, chunks: list[dict[str, object]]) -> Path:
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(chunks), encoding="utf-8")
    return path


def _chunk(chunk_id: str = "id-1", text: str = "A handbook passage.") -> dict[str, object]:
    return {"chunk_id": chunk_id, "filename": "guide.pdf", "page_number": 3,
            "chunk_index": 1, "text": text, "character_count": len(text)}


def test_valid_generation_dimension_batch_metadata_and_normalization(tmp_path: Path) -> None:
    model = FakeModel()
    output = tmp_path / "embeddings.json"
    result = generate_embeddings(_input(tmp_path, [_chunk(), _chunk("id-2")]), output,
                                 batch_size=2, model=model)
    assert len(model.calls) == 1 and model.calls[0][1] == 2
    first = result["embeddings"][0]
    assert len(first["embedding"]) == 384
    assert math.isclose(sum(value * value for value in first["embedding"]), 1.0)
    assert first["chunk_id"] == "id-1" and first["filename"] == "guide.pdf"
    assert first["page_number"] == 3 and first["chunk_index"] == 1
    assert first["text"] == "A handbook passage." and first["character_count"] == 19
    assert json.loads(output.read_text(encoding="utf-8"))["normalized"] is True


@pytest.mark.parametrize("chunks", [[], [{**_chunk(), "text": "  "}]])
def test_empty_or_invalid_content_rejected(tmp_path: Path, chunks: list[dict[str, object]]) -> None:
    with pytest.raises(EmbeddingError):
        load_chunks(_input(tmp_path, chunks))


def test_missing_input_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "missing.json")


def test_invalid_json_input(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(EmbeddingError, match="Invalid JSON"):
        load_chunks(path)


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingError, match="Duplicate"):
        load_chunks(_input(tmp_path, [_chunk(), _chunk()]))


def test_token_limit_validation(tmp_path: Path) -> None:
    chunks = [_chunk(text="one two three four five")]
    model = FakeModel()
    model.max_seq_length = 4
    oversized = validate_token_limits(chunks, model)
    assert oversized[0]["token_count"] == 5
    with pytest.raises(EmbeddingError, match="token limit"):
        generate_embeddings(_input(tmp_path, chunks), tmp_path / "out.json", model=model)


def test_question_embedding_uses_normalized_model_vector() -> None:
    vector = embed_question("How do I register?", model=FakeModel())
    assert len(vector) == 384
    assert math.isclose(sum(value * value for value in vector), 1.0)


def test_model_failure_does_not_replace_existing_output(tmp_path: Path) -> None:
    class BrokenModel(FakeModel):
        def encode(self, *_args: object, **_kwargs: object) -> list[list[float]]:
            raise OSError("model unavailable")

    output = tmp_path / "embeddings.json"
    output.write_text("previous valid data", encoding="utf-8")
    with pytest.raises(RuntimeError, match="generation failed"):
        generate_embeddings(_input(tmp_path, [_chunk()]), output, model=BrokenModel())
    assert output.read_text(encoding="utf-8") == "previous valid data"

