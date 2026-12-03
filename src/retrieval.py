"""Local semantic retrieval from the University of Ruhuna handbook."""

from __future__ import annotations

import json
import math
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError

from src.embeddings import (
    DEFAULT_DEVICE,
    DEFAULT_MODEL_NAME,
    EXPECTED_DIMENSION,
    EmbeddingError,
    embed_question,
    load_embedding_model,
)
from src.vector_store import (
    COLLECTION_NAME,
    DEFAULT_DATABASE_DIR,
    DISTANCE_METRIC,
    open_database,
)


DEFAULT_TOP_K = 5
COSINE_ROUNDING_TOLERANCE = 1e-5
TABLE_OF_CONTENTS_PDF_PAGES = (4, 5, 6, 7, 8)
_PRINTED_PAGE_RE = re.compile(
    r"(?im)^\s*Academic Year\s+\d{4}/\d{4},\s*\d+(?:st|nd|rd|th)\s+Batch\s+([ivxlcdm]+|\d+)\b"
)
_MEANINGLESS_SINGLE_WORDS = {"asdf", "asdfgh", "qwerty", "zxcv", "lorem", "ipsum", "blah"}
_EXTRACTED_PAGES_FILE = DEFAULT_DATABASE_DIR.parent / "data" / "extracted_pages.json"


class RetrievalError(Exception):
    """Base error raised when a handbook search cannot be completed."""


class InvalidQuestionError(RetrievalError, ValueError):
    """Raised for empty or invalid student questions."""


class DatabaseNotFoundError(RetrievalError, FileNotFoundError):
    """Raised when the expected persistent database does not exist."""


class CollectionNotFoundError(RetrievalError):
    """Raised when the database does not contain the handbook collection."""


class CollectionConfigurationError(RetrievalError):
    """Raised when a collection does not match the handbook embedding setup."""


class EmptyCollectionError(RetrievalError):
    """Raised when the handbook collection has no records to retrieve."""


@lru_cache(maxsize=2)
def get_cached_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load one model per process/model name and reuse it for later searches."""
    return load_embedding_model(
        model_name=model_name,
        device=DEFAULT_DEVICE,
        local_files_only=True,
    )


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")


def _validate_threshold(min_similarity: float | None) -> None:
    if min_similarity is None:
        return
    if isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float)):
        raise ValueError("min_similarity must be a number between -1 and 1.")
    if not math.isfinite(min_similarity) or not -1.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be a finite number between -1 and 1.")


def _validate_question(question: str) -> None:
    if not isinstance(question, str) or not question.strip():
        raise InvalidQuestionError("Please enter a non-empty question.")
    tokens = re.findall(r"[^\W_]+", question, flags=re.UNICODE)
    normalized = " ".join(tokens).casefold()
    all_tokens_are_noise = all(
        len(token) == 1 or token.casefold() in _MEANINGLESS_SINGLE_WORDS
        for token in tokens
    )
    if not tokens or all_tokens_are_noise or (len(tokens) == 1 and normalized in _MEANINGLESS_SINGLE_WORDS):
        raise InvalidQuestionError("Please enter a meaningful question, such as 'GPA' or 'How do I register?'.")


def _printed_page_number(text: str) -> int | str | None:
    """Read the printed handbook page marker when it appears in a chunk header."""
    match = _PRINTED_PAGE_RE.search(text)
    if not match:
        return None
    value = match.group(1)
    return int(value) if value.isdigit() else value.lower()


def _load_printed_page_map() -> dict[tuple[str, int], int | str]:
    """Map PDF pages to the printed handbook page marker when extraction is available."""
    try:
        pages = json.loads(_EXTRACTED_PAGES_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    result: dict[tuple[str, int], int | str] = {}
    for page in pages if isinstance(pages, list) else []:
        if not isinstance(page, dict):
            continue
        filename = page.get("filename")
        pdf_page = page.get("page_number")
        text = page.get("text")
        if isinstance(filename, str) and isinstance(pdf_page, int) and isinstance(text, str):
            printed = _printed_page_number(text)
            if printed is not None:
                result[(filename, pdf_page)] = printed
    return result


def identify_table_of_contents_chunks(collection: Collection) -> set[str]:
    """Return IDs on the verified contents pages (PDF pages 4–8, printed iv–viii)."""
    try:
        records = collection.get(
            where={"page_number": {"$in": list(TABLE_OF_CONTENTS_PDF_PAGES)}},
            include=[],
        )
    except Exception as exc:
        raise RetrievalError(f"Could not identify table-of-contents chunks: {exc}") from exc
    return set(records["ids"])


def open_handbook_collection(database_dir: Path = DEFAULT_DATABASE_DIR) -> Collection:
    """Open and validate the existing collection without creating anything."""
    database_dir = Path(database_dir).resolve()
    database_file = database_dir / "chroma.sqlite3"
    if not database_file.is_file():
        raise DatabaseNotFoundError(f"Persistent ChromaDB database not found: {database_dir}")
    try:
        client = open_database(database_dir)
    except Exception as exc:
        raise RetrievalError(f"Could not open handbook database: {exc}") from exc

    try:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
    except NotFoundError as exc:
        raise CollectionNotFoundError(
            f"Collection {COLLECTION_NAME!r} was not found in {database_dir}. "
            "Build the vector database before searching."
        ) from exc
    except Exception as exc:
        raise RetrievalError(f"Could not open collection {COLLECTION_NAME!r}: {exc}") from exc

    metadata = collection.metadata or {}
    expected = {
        "embedding_model": DEFAULT_MODEL_NAME,
        "embedding_dimensions": EXPECTED_DIMENSION,
        "embedding_normalized": True,
        "hnsw:space": DISTANCE_METRIC,
    }
    for key, expected_value in expected.items():
        if metadata.get(key) != expected_value:
            raise CollectionConfigurationError(
                f"Collection {COLLECTION_NAME!r} has incompatible {key}: "
                f"found {metadata.get(key)!r}, expected {expected_value!r}."
            )
    # Chroma stores the configured HNSW distance here; reading its legacy
    # configuration object also loads a deprecated embedding-function schema.
    try:
        if collection.count() <= 0:
            raise EmptyCollectionError(f"Collection {COLLECTION_NAME!r} contains no handbook records.")
    except EmptyCollectionError:
        raise
    except Exception as exc:
        raise RetrievalError(f"Could not inspect collection {COLLECTION_NAME!r}: {exc}") from exc
    return collection


def build_context(results: list[dict[str, Any]]) -> str:
    """Format complete retrieved passages with stable source labels and page numbers."""
    passages = []
    for index, result in enumerate(results, start=1):
        filename = result.get("filename") or "Unknown source"
        pdf_page = result.get("pdf_page_number", result.get("page_number"))
        printed_page = result.get("printed_page_number")
        pdf_label = f"PDF page {pdf_page}" if pdf_page is not None else "PDF page unknown"
        printed_label = (
            f"printed handbook page {printed_page}"
            if printed_page is not None
            else "printed handbook page not present in chunk"
        )
        text = result.get("text", "")
        passages.append(f"[Source {index}: {filename}, {pdf_label}; {printed_label}]\n{text}")
    return "\n\n".join(passages)


class HandbookRetriever:
    """Reusable, read-only retrieval session with a lazily loaded MiniLM model."""

    def __init__(
        self,
        database_dir: Path = DEFAULT_DATABASE_DIR,
        model: Any | None = None,
        collection: Collection | None = None,
    ) -> None:
        self.collection = (
            collection if collection is not None else open_handbook_collection(database_dir)
        )
        self.model_name = DEFAULT_MODEL_NAME
        self._model = model
        self._toc_chunk_ids: set[str] | None = None
        self._printed_page_map = _load_printed_page_map()

    @property
    def model(self) -> Any:
        """Return an injected model or the process-cached real model."""
        if self._model is None:
            self._model = get_cached_embedding_model(self.model_name)
        return self._model

    def search(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float | None = None,
        exclude_table_of_contents: bool = False,
    ) -> dict[str, Any]:
        """Embed a question, query nearest chunks and optionally filter by similarity."""
        started = time.perf_counter()
        _validate_question(question)
        _validate_top_k(top_k)
        _validate_threshold(min_similarity)
        try:
            available_records = self.collection.count()
        except Exception as exc:
            raise RetrievalError(f"Could not read handbook record count: {exc}") from exc
        if available_records <= 0:
            raise EmptyCollectionError(f"Collection {COLLECTION_NAME!r} contains no handbook records.")

        where = None
        excluded_toc_count = 0
        if exclude_table_of_contents:
            if self._toc_chunk_ids is None:
                self._toc_chunk_ids = identify_table_of_contents_chunks(self.collection)
            excluded_toc_count = len(self._toc_chunk_ids)
            where = {"page_number": {"$nin": list(TABLE_OF_CONTENTS_PDF_PAGES)}}
            if excluded_toc_count >= available_records:
                return {
                    "question": question,
                    "embedding_model": self.model_name,
                    "collection_name": COLLECTION_NAME,
                    "available_records": available_records,
                    "searchable_records": 0,
                    "excluded_toc_records": excluded_toc_count,
                    "exclude_table_of_contents": True,
                    "requested_top_k": top_k,
                    "retrieved_count": 0,
                    "model_initialization_time_seconds": 0.0,
                    "embedding_time_seconds": 0.0,
                    "retrieval_time_seconds": 0.0,
                    "total_time_seconds": time.perf_counter() - started,
                    "results": [],
                }

        model_initialization_time = 0.0
        if self._model is None:
            model_started = time.perf_counter()
            _ = self.model
            model_initialization_time = time.perf_counter() - model_started

        embedding_started = time.perf_counter()
        try:
            query_vector = embed_question(question, model=self.model, model_name=self.model_name)
        except Exception as exc:
            if isinstance(exc, RetrievalError):
                raise
            raise RetrievalError(f"Could not embed the question: {exc}") from exc
        embedding_time = time.perf_counter() - embedding_started
        if len(query_vector) != EXPECTED_DIMENSION:
            raise RetrievalError(
                f"Question embedding has {len(query_vector)} dimensions; expected {EXPECTED_DIMENSION}."
            )
        if not all(math.isfinite(value) for value in query_vector):
            raise RetrievalError("Question embedding contains a non-finite value.")
        vector_norm = math.sqrt(sum(value * value for value in query_vector))
        if abs(vector_norm - 1.0) > 1e-3:
            raise RetrievalError(f"Question embedding is not normalized (L2 norm {vector_norm:.6f}).")

        retrieval_started = time.perf_counter()
        try:
            query = self.collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, available_records - excluded_toc_count),
                include=["documents", "metadatas", "distances"],
                where=where,
            )
        except Exception as exc:
            raise RetrievalError(f"ChromaDB query failed: {exc}") from exc
        retrieval_time = time.perf_counter() - retrieval_started

        ids = query.get("ids", [[]])[0]
        documents = query.get("documents", [[]])[0]
        metadatas = query.get("metadatas", [[]])[0]
        distances = query.get("distances", [[]])[0]
        results: list[dict[str, Any]] = []
        for record_id, text, metadata, raw_distance in zip(ids, documents, metadatas, distances):
            distance = float(raw_distance)
            if not math.isfinite(distance):
                continue
            # Tiny HNSW floating point errors can place cosine distances outside [0, 2].
            if -COSINE_ROUNDING_TOLERANCE <= distance < 0:
                distance = 0.0
            elif 2.0 < distance <= 2.0 + COSINE_ROUNDING_TOLERANCE:
                distance = 2.0
            similarity = 1.0 - distance
            if -1.0 - COSINE_ROUNDING_TOLERANCE <= similarity < -1.0:
                similarity = -1.0
            elif 1.0 < similarity <= 1.0 + COSINE_ROUNDING_TOLERANCE:
                similarity = 1.0
            item = {
                "rank": 0,
                "chunk_id": record_id,
                "text": text or "",
                "filename": (metadata or {}).get("filename"),
                "page_number": (metadata or {}).get("page_number"),
                "pdf_page_number": (metadata or {}).get("page_number"),
                "printed_page_number": self._printed_page_map.get(
                    ((metadata or {}).get("filename"), (metadata or {}).get("page_number")),
                    _printed_page_number(text or ""),
                ),
                "chunk_index": (metadata or {}).get("chunk_index"),
                "cosine_distance": distance,
                "cosine_similarity": similarity,
            }
            if min_similarity is None or similarity + COSINE_ROUNDING_TOLERANCE >= min_similarity:
                results.append(item)

        results.sort(key=lambda result: result["cosine_distance"])
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        return {
            "question": question,
            "embedding_model": self.model_name,
            "collection_name": COLLECTION_NAME,
            "available_records": available_records,
            "searchable_records": available_records - excluded_toc_count,
            "excluded_toc_records": excluded_toc_count,
            "exclude_table_of_contents": exclude_table_of_contents,
            "requested_top_k": top_k,
            "retrieved_count": len(results),
            "model_initialization_time_seconds": model_initialization_time,
            "embedding_time_seconds": embedding_time,
            "retrieval_time_seconds": retrieval_time,
            "total_time_seconds": time.perf_counter() - started,
            "results": results,
        }


def search_handbook(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float | None = None,
    exclude_table_of_contents: bool = False,
    *,
    database_dir: Path = DEFAULT_DATABASE_DIR,
    model: Any | None = None,
) -> dict[str, Any]:
    """One-call retrieval helper; interactive callers should reuse a retriever instance."""
    return HandbookRetriever(database_dir=database_dir, model=model).search(
        question,
        top_k=top_k,
        min_similarity=min_similarity,
        exclude_table_of_contents=exclude_table_of_contents,
    )
