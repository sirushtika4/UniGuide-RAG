"""Thread-safe local adapter around the existing RuhEng AI RAG backend."""

from __future__ import annotations

import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st
from ollama import Client

from src.embeddings import DEFAULT_MODEL_NAME
from src.generation import DEFAULT_GENERATION_MODEL, GenerationConfig
from src.rag_pipeline import PipelineConfig, RAGPipeline
from src.retrieval import (
    DEFAULT_TOP_K,
    HandbookRetriever,
    open_handbook_collection,
)
from src.vector_store import COLLECTION_NAME, DEFAULT_DATABASE_DIR


PROJECT_DIR = Path(__file__).resolve().parents[2]
HANDBOOK_YEAR = "2023/2024"
HANDBOOK_BATCH = "25th Batch"


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _is_cloud_name(name: str) -> bool:
    suffix = name.casefold().rsplit(":", 1)[-1]
    return suffix == "cloud" or "-cloud" in suffix


def _embedding_cache_is_available() -> bool:
    hf_home = Path(os.environ.get("HF_HOME", PROJECT_DIR / ".cache" / "huggingface"))
    snapshots = hf_home / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots"
    if not snapshots.is_dir():
        return False
    return any(
        (snapshot / "config.json").is_file()
        and any((snapshot / weight).is_file() for weight in ("model.safetensors", "pytorch_model.bin"))
        for snapshot in snapshots.iterdir()
        if snapshot.is_dir()
    )


@st.cache_data(ttl=20, show_spinner=False)
def read_system_status(selected_model: str) -> dict[str, Any]:
    """Probe local services and the existing database; never create or mutate them."""
    generation_config = GenerationConfig.from_env()
    ollama_status: dict[str, Any] = {"available": False, "models": [], "error": None}
    try:
        client = Client(host=generation_config.host, timeout=3.0, trust_env=False)
        response = client.list()
        models = _field(response, "models", []) or []
        names = sorted(
            {
                name
                for item in models
                if isinstance((name := _field(item, "model") or _field(item, "name")), str)
                and not _is_cloud_name(name)
            }
        )
        ollama_status.update(available=True, models=names)
    except Exception:
        ollama_status["error"] = "Ollama is not reachable at the configured local endpoint."

    database_status: dict[str, Any] = {
        "available": False,
        "collection_available": False,
        "count": None,
        "filename": None,
        "error": None,
    }
    database_file = DEFAULT_DATABASE_DIR / "chroma.sqlite3"
    if database_file.is_file():
        try:
            collection = open_handbook_collection(DEFAULT_DATABASE_DIR)
            first_record = collection.get(limit=1, include=["metadatas"])
            metadata = (first_record.get("metadatas") or [None])[0] or {}
            database_status.update(
                available=True,
                collection_available=True,
                count=collection.count(),
                filename=metadata.get("filename"),
            )
        except Exception:
            database_status["error"] = "The local handbook collection could not be opened or validated."
    else:
        database_status["error"] = "The local ChromaDB database has not been built."

    embedding_available = _embedding_cache_is_available()
    return {
        "ollama": ollama_status,
        "selected_model": selected_model or DEFAULT_GENERATION_MODEL,
        "selected_model_installed": selected_model in ollama_status["models"],
        "embedding_model": DEFAULT_MODEL_NAME,
        "embedding_available": embedding_available,
        "database": database_status,
        "collection_name": COLLECTION_NAME,
    }


class RAGBackend:
    """Serialize calls that share the cached Sentence Transformers model and DB client."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._retriever: HandbookRetriever | None = None

    def refresh(self) -> None:
        with self._lock:
            self._retriever = None
        read_system_status.clear()

    def status(self, selected_model: str) -> dict[str, Any]:
        with self._lock:
            return read_system_status(selected_model)

    def ask(self, question: str, settings: dict[str, Any]) -> dict[str, Any]:
        """Call the existing pipeline once and return its validated structured result."""
        with self._lock:
            try:
                if self._retriever is None:
                    self._retriever = HandbookRetriever()
                env_config = GenerationConfig.from_env()
                generation_config = replace(
                    env_config,
                    model=str(settings.get("model") or DEFAULT_GENERATION_MODEL),
                    temperature=float(settings.get("temperature", env_config.temperature)),
                )
                pipeline_config = PipelineConfig(
                    top_k=int(settings.get("top_k", DEFAULT_TOP_K)),
                    min_similarity=(
                        float(settings["min_similarity"])
                        if settings.get("use_min_similarity", True)
                        else None
                    ),
                    exclude_table_of_contents=bool(settings.get("exclude_toc", True)),
                    context_window=generation_config.context_window,
                    max_output_tokens=generation_config.max_output_tokens,
                )
                pipeline = RAGPipeline(
                    retriever=self._retriever,
                    config=pipeline_config,
                    generation_config=generation_config,
                    search_only_fallback=True,
                )
                return pipeline.ask(question)
            except Exception:
                return {
                    "question": question,
                    "answer": None,
                    "status": "retrieval_error",
                    "error": "RuhEng AI could not access the local handbook service. Check database and model status, then retry.",
                    "cited_sources": [],
                    "retrieved_passages": [],
                    "context_passages": [],
                    "fallback_label": None,
                    "fallback_passages": [],
                    "num_retrieved_chunks": 0,
                    "num_context_chunks": 0,
                    "num_cited_sources": 0,
                    "prompt_tokens": None,
                    "prompt_tokens_estimated": False,
                    "output_tokens": None,
                    "model_name": settings.get("model", DEFAULT_GENERATION_MODEL),
                    "times": {},
                }


@st.cache_resource(show_spinner=False)
def get_backend() -> RAGBackend:
    """Return a process-shared adapter whose operations are guarded by a lock."""
    return RAGBackend()
