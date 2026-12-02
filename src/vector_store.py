"""Validated local ChromaDB storage for precomputed handbook embeddings."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from chromadb.api.models.Collection import Collection


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_FILE = PROJECT_DIR / "data" / "embeddings.json"
DEFAULT_DATABASE_DIR = PROJECT_DIR / "vector_db"
COLLECTION_NAME = "university_handbook"
EXPECTED_DIMENSION = 384
DEFAULT_BATCH_SIZE = 100
DISTANCE_METRIC = "cosine"
NORMALIZATION_TOLERANCE = 1e-3


class VectorStoreError(Exception):
    """Base error for invalid input or database state."""


class InputValidationError(VectorStoreError):
    """Raised when embeddings.json does not meet the storage contract."""


class IncompatibleCollectionError(VectorStoreError):
    """Raised when an existing collection cannot safely accept these vectors."""


def load_embeddings(input_file: Path = DEFAULT_INPUT_FILE) -> dict[str, Any]:
    """Load and fully validate embeddings before opening or changing a database."""
    input_file = Path(input_file)
    if not input_file.is_file():
        raise FileNotFoundError(f"Embedding input file not found: {input_file}")
    try:
        with input_file.open("r", encoding="utf-8") as source:
            payload = json.load(source)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputValidationError(f"Invalid JSON in {input_file}: {exc}") from exc
    _validate_payload(payload)
    return payload


def _validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise InputValidationError("Input must be a JSON object.")
    model = payload.get("model_name")
    dimension = payload.get("vector_dimension")
    normalized = payload.get("normalized")
    records = payload.get("embeddings")
    if not isinstance(model, str) or not model.strip():
        raise InputValidationError("model_name must be a non-empty string.")
    if type(dimension) is not int or dimension != EXPECTED_DIMENSION:
        raise InputValidationError(f"vector_dimension must be {EXPECTED_DIMENSION}.")
    if normalized is not True:
        raise InputValidationError("Input must declare normalized=true.")
    if not isinstance(records, list) or not records:
        raise InputValidationError("embeddings must be a non-empty list.")

    seen: set[str] = set()
    for index, record in enumerate(records):
        prefix = f"embeddings[{index}]"
        if not isinstance(record, dict):
            raise InputValidationError(f"{prefix} must be an object.")
        record_id = record.get("chunk_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise InputValidationError(f"{prefix}.chunk_id must be a non-empty string.")
        if record_id in seen:
            raise InputValidationError(f"Duplicate chunk ID: {record_id}")
        seen.add(record_id)
        document = record.get("text")
        if not isinstance(document, str) or not document.strip():
            raise InputValidationError(f"{prefix}.text must be a non-empty string.")
        vector = record.get("embedding")
        if not isinstance(vector, list) or len(vector) != EXPECTED_DIMENSION:
            raise InputValidationError(f"{prefix}.embedding must contain exactly {EXPECTED_DIMENSION} values.")
        norm_squared = 0.0
        for value_index, value in enumerate(vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise InputValidationError(f"{prefix}.embedding[{value_index}] must be a finite number.")
            norm_squared += float(value) ** 2
        norm = math.sqrt(norm_squared)
        if abs(norm - 1.0) > NORMALIZATION_TOLERANCE:
            raise InputValidationError(
                f"{prefix}.embedding is not normalized (L2 norm {norm:.6f}; tolerance {NORMALIZATION_TOLERANCE})."
            )
        for key in ("filename", "page_number", "chunk_index", "character_count", "token_count"):
            if key in record and not _valid_metadata_value(key, record[key]):
                raise InputValidationError(f"{prefix}.{key} has invalid metadata value {record[key]!r}.")
        for key, value in record.items():
            if key in {"chunk_id", "text", "embedding"}:
                continue
            if not isinstance(key, str) or not key.strip():
                raise InputValidationError(f"{prefix} contains an invalid metadata key.")
            if not isinstance(value, (str, int, float, bool)) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise InputValidationError(f"{prefix}.{key} is not valid scalar ChromaDB metadata.")


def _valid_metadata_value(key: str, value: Any) -> bool:
    if key == "filename":
        return isinstance(value, str) and bool(value.strip())
    if key in {"page_number", "chunk_index", "character_count", "token_count"}:
        return type(value) is int and value >= 0 and (key != "page_number" or value > 0)
    return value is None or isinstance(value, (str, int, float, bool))


def open_database(database_dir: Path = DEFAULT_DATABASE_DIR) -> Any:
    """Open a persistent ChromaDB database at a project-relative directory."""
    path = Path(database_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    try:
        return chromadb.PersistentClient(
            path=str(path),
            settings=Settings(anonymized_telemetry=False),
        )
    except Exception as exc:
        raise VectorStoreError(f"Could not open ChromaDB at {path}: {exc}") from exc


def get_collection_info(collection: Collection) -> dict[str, Any]:
    """Return stable, useful details about a collection."""
    metadata = collection.metadata or {}
    configuration = collection.configuration or {}
    return {
        "name": collection.name,
        "count": collection.count(),
        "metadata": dict(metadata),
        "configuration": {
            "hnsw": configuration.get("hnsw"),
            "spann": configuration.get("spann"),
            "embedding_function": "disabled" if collection._embedding_function is None else "configured",
        },
    }


def fetch_records_by_id(collection: Collection, record_ids: list[str]) -> dict[str, Any]:
    """Fetch IDs, text, metadata and vectors for the requested records."""
    if not record_ids:
        return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
    try:
        return collection.get(ids=record_ids, include=["documents", "metadatas", "embeddings"])
    except Exception as exc:
        raise VectorStoreError(f"Could not fetch records: {exc}") from exc


def _collection_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "hnsw:space": DISTANCE_METRIC,
        "embedding_model": payload["model_name"],
        "embedding_dimensions": payload["vector_dimension"],
        "embedding_normalized": payload["normalized"],
        "normalization": "L2 unit vectors; validated within 1e-3",
    }


def _open_or_create_collection(
    client: Any, payload: dict[str, Any], rebuild: bool, allow_rebuild: bool
) -> Collection:
    try:
        names = {item.name for item in client.list_collections()}
        if COLLECTION_NAME in names and rebuild:
            if not allow_rebuild:
                raise IncompatibleCollectionError(
                    f"Rebuilding {COLLECTION_NAME!r} requires explicit authorization."
                )
            client.delete_collection(COLLECTION_NAME)
            names.remove(COLLECTION_NAME)
        if COLLECTION_NAME not in names:
            return client.create_collection(
                name=COLLECTION_NAME,
                metadata=_collection_metadata(payload),
                configuration={"hnsw": {"space": DISTANCE_METRIC}},
                embedding_function=None,
            )
        collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
        _validate_collection(collection, payload)
        return collection
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Could not initialize collection {COLLECTION_NAME}: {exc}") from exc


def _validate_collection(collection: Collection, payload: dict[str, Any]) -> None:
    metadata = collection.metadata or {}
    expected = _collection_metadata(payload)
    for key in ("hnsw:space", "embedding_model", "embedding_dimensions", "embedding_normalized"):
        if metadata.get(key) != expected[key]:
            raise IncompatibleCollectionError(
                f"Collection {collection.name!r} has incompatible {key}: "
                f"found {metadata.get(key)!r}, expected {expected[key]!r}. Use explicit rebuild after review."
            )
    config = collection.configuration or {}
    configured_space = (config.get("hnsw") or {}).get("space")
    if configured_space and configured_space != DISTANCE_METRIC:
        raise IncompatibleCollectionError(
            f"Collection uses {configured_space!r} distance; expected {DISTANCE_METRIC!r}."
        )
    if collection.count():
        existing = collection.get(include=[])
        existing_ids = set(existing["ids"])
        input_ids = {record["chunk_id"] for record in payload["embeddings"]}
        stale_ids = existing_ids - input_ids
        if stale_ids:
            preview = sorted(stale_ids)[:5]
            raise IncompatibleCollectionError(
                f"Collection contains {len(stale_ids)} stale record ID(s), for example {preview}. "
                "Use explicit rebuild after review."
            )


def build_collection(
    input_file: Path = DEFAULT_INPUT_FILE,
    database_dir: Path = DEFAULT_DATABASE_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    *,
    rebuild: bool = False,
    allow_rebuild: bool = False,
) -> tuple[Any, Collection, dict[str, int]]:
    """Validate, then upsert records in batches; optionally replace this collection only."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    payload = load_embeddings(input_file)  # Complete validation precedes database mutation.
    client = open_database(database_dir)
    collection = _open_or_create_collection(client, payload, rebuild, allow_rebuild)
    before = collection.count()
    records = payload["embeddings"]
    try:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            collection.upsert(
                ids=[record["chunk_id"] for record in batch],
                documents=[record["text"] for record in batch],
                embeddings=[record["embedding"] for record in batch],
                metadatas=[
                    {key: value for key, value in record.items() if key not in {"chunk_id", "text", "embedding"}}
                    for record in batch
                ],
            )
    except Exception as exc:
        raise VectorStoreError(f"Could not upsert handbook records: {exc}") from exc
    after = collection.count()
    stored_ids = set(collection.get(include=[])["ids"])
    expected_ids = {record["chunk_id"] for record in records}
    if after != len(records) or stored_ids != expected_ids:
        raise VectorStoreError(
            f"Post-build validation failed: expected {len(expected_ids)} matching IDs, "
            f"found {after} records and {len(stored_ids & expected_ids)} matching IDs."
        )
    return client, collection, {"before": before, "input": len(records), "upserted": len(records), "after": after}
