"""Generate and validate local Sentence Transformers embeddings."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DEVICE = "cpu"
DEFAULT_BATCH_SIZE = 32
EXPECTED_DIMENSION = 384
NORMALIZE = True
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "chunks.json"
OUTPUT_FILE = PROJECT_DIR / "data" / "embeddings.json"


class EmbeddingError(ValueError):
    """Raised for invalid inputs, token limits or invalid model results."""


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME, device: str = DEFAULT_DEVICE,
                        local_files_only: bool = False) -> Any:
    """Load SentenceTransformer lazily, with a useful dependency/download error."""
    # Keep downloads in the project cache, which is writable in restricted setups.
    os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".cache" / "huggingface"))
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Sentence Transformers is not installed; install requirements.txt.") from exc
    try:
        return SentenceTransformer(model_name, device=device, local_files_only=local_files_only)
    except Exception as exc:
        raise RuntimeError(f"Could not load embedding model '{model_name}': {exc}") from exc


def load_chunks(input_file: Path = INPUT_FILE) -> list[dict[str, Any]]:
    """Read and validate chunk records; fail clearly on missing or invalid files."""
    try:
        with input_file.open("r", encoding="utf-8") as handle:
            chunks = json.load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Chunk input file not found: {input_file}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EmbeddingError(f"Invalid JSON in {input_file}: {exc}") from exc
    if not isinstance(chunks, list):
        raise EmbeddingError("Chunk input must be a JSON list.")
    if not chunks:
        raise EmbeddingError("Chunk input is empty; generate chunks before embeddings.")
    seen: set[str] = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise EmbeddingError(f"Chunk at index {index} must be an object.")
        chunk_id, text = chunk.get("chunk_id"), chunk.get("text")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise EmbeddingError(f"Chunk at index {index} has a missing or invalid chunk_id.")
        if chunk_id in seen:
            raise EmbeddingError(f"Duplicate chunk ID: {chunk_id}")
        seen.add(chunk_id)
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError(f"Chunk '{chunk_id}' has empty or invalid text.")
    return chunks


def _token_limit(model: Any) -> int | None:
    tokenizer = getattr(model, "tokenizer", None)
    limit = getattr(model, "max_seq_length", None)
    if limit is None and tokenizer is not None:
        limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(limit, int) and 0 < limit < 1_000_000:
        return limit
    return None


def _token_count(model: Any, text: str) -> int | None:
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        return None
    encoded = tokenizer(text, add_special_tokens=True, truncation=False)
    ids = encoded.get("input_ids") if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def validate_token_limits(chunks: list[dict[str, Any]], model: Any) -> list[dict[str, Any]]:
    """Return oversized chunk details; never allow the model to silently truncate."""
    limit = _token_limit(model)
    if limit is None:
        return []
    oversized = []
    for chunk in chunks:
        count = _token_count(model, chunk["text"])
        if count is not None and count > limit:
            oversized.append({"chunk_id": chunk["chunk_id"], "token_count": count,
                              "token_limit": limit, "page_number": chunk.get("page_number")})
    return oversized


def _normalize_vector(vector: Any) -> list[float]:
    """Convert a model vector to finite, unit-length Python floats."""
    values = [float(value) for value in vector]
    if len(values) != EXPECTED_DIMENSION:
        raise EmbeddingError(f"Expected {EXPECTED_DIMENSION} dimensions, got {len(values)}.")
    if not all(math.isfinite(value) for value in values):
        raise EmbeddingError("Embedding vector contains non-finite values.")
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        raise EmbeddingError("Embedding vector has zero length and cannot be normalized.")
    return [value / norm for value in values]


def embed_question(question: str, model: Any | None = None,
                   model_name: str = DEFAULT_MODEL_NAME, device: str = DEFAULT_DEVICE) -> list[float]:
    """Generate a normalized vector for a question using the same configured model."""
    if not isinstance(question, str) or not question.strip():
        raise EmbeddingError("Question must be a non-empty string.")
    model = model or load_embedding_model(model_name, device)
    oversized = validate_token_limits([{"chunk_id": "question", "text": question}], model)
    if oversized:
        item = oversized[0]
        raise EmbeddingError(f"Question has {item['token_count']} tokens; model limit is "
                             f"{item['token_limit']}. Shorten the question before embedding.")
    vectors = model.encode([question], batch_size=1, convert_to_numpy=True,
                           normalize_embeddings=NORMALIZE, show_progress_bar=False)
    if len(vectors) != 1:
        raise EmbeddingError("Model did not return exactly one question embedding.")
    return _normalize_vector(vectors[0])


def save_embeddings(result: dict[str, Any], output_file: Path = OUTPUT_FILE) -> None:
    """Atomically replace output only after a complete valid result is ready."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=output_file.parent, delete=False, suffix=".tmp") as handle:
            temp_name = handle.name
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temp_name, output_file)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def generate_embeddings(input_file: Path = INPUT_FILE, output_file: Path = OUTPUT_FILE,
                        model_name: str = DEFAULT_MODEL_NAME, device: str = DEFAULT_DEVICE,
                        batch_size: int = DEFAULT_BATCH_SIZE, model: Any | None = None) -> dict[str, Any]:
    """Embed all chunks in batches and save metadata only after full validation."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    chunks = load_chunks(input_file)
    loaded_model = model or load_embedding_model(model_name, device)
    oversized = validate_token_limits(chunks, loaded_model)
    if oversized:
        ids = ", ".join(f"{item['chunk_id']} ({item['token_count']}/{item['token_limit']} tokens)"
                         for item in oversized)
        raise EmbeddingError(f"Found {len(oversized)} chunk(s) above the model token limit: {ids}. "
                             "No output was written. Use token-aware chunking before embedding.")
    try:
        vectors = loaded_model.encode([chunk["text"] for chunk in chunks], batch_size=batch_size,
                                      convert_to_numpy=True, normalize_embeddings=NORMALIZE,
                                      show_progress_bar=True)
    except Exception as exc:
        raise RuntimeError(f"Embedding generation failed: {exc}") from exc
    if len(vectors) != len(chunks):
        raise EmbeddingError(f"Model returned {len(vectors)} vectors for {len(chunks)} chunks.")
    records = [{**chunk, "embedding": _normalize_vector(vector)}
               for chunk, vector in zip(chunks, vectors)]
    result = {"model_name": model_name, "vector_dimension": EXPECTED_DIMENSION,
              "normalized": NORMALIZE, "embeddings": records}
    save_embeddings(result, output_file)
    return result


def run_embedding_pipeline(input_file: Path = INPUT_FILE, output_file: Path = OUTPUT_FILE,
                           model_name: str = DEFAULT_MODEL_NAME, device: str = DEFAULT_DEVICE,
                           batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    """Run embedding generation once and print status, timing and a sample vector."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    started = time.perf_counter()
    chunks = load_chunks(input_file)
    model = load_embedding_model(model_name, device)
    oversized = validate_token_limits(chunks, model)
    print(f"Embedding model: {model_name}")
    print(f"Processing device: {device}")
    print(f"Total input chunks: {len(chunks)}")
    print(f"Batch size: {batch_size}")
    print(f"Number of oversized chunks: {len(oversized)}")
    if oversized:
        for item in oversized:
            print(f"OVERSIZED: chunk {item['chunk_id']} page {item['page_number']}: "
                  f"{item['token_count']} tokens (limit {item['token_limit']})")
        raise EmbeddingError("Token limit exceeded. Use token-aware chunking before proceeding.")
    result = generate_embeddings(input_file, output_file, model_name, device, batch_size, model)
    records = result["embeddings"]
    print(f"Successfully generated embeddings: {len(records)}")
    print(f"Embedding dimensions: {result['vector_dimension']}")
    print(f"Total processing time: {time.perf_counter() - started:.2f} seconds")
    print(f"Output file: {output_file}")
    first = records[0]
    metadata = {key: first.get(key) for key in
                ("chunk_id", "filename", "page_number", "chunk_index", "character_count")}
    print("First embedding preview:")
    print(json.dumps({"metadata": metadata, "first_10_values": first["embedding"][:10]}, indent=2))
    return result
