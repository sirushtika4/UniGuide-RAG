"""Opt-in read-only integration against local ChromaDB, MiniLM, and Ollama.

Run with RUN_OLLAMA_INTEGRATION=1 after installing Ollama and pulling the
configured local model. No production database writes are performed.
"""

from __future__ import annotations

import os

import pytest

from src.generation import GenerationConfig, OllamaGenerator
from src.rag_pipeline import RAGPipeline
from src.retrieval import HandbookRetriever


pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_OLLAMA_INTEGRATION") != "1",
    reason="set RUN_OLLAMA_INTEGRATION=1 to run the local RAG integration check",
)


def test_local_ollama_generates_cited_handbook_answer() -> None:
    retriever = HandbookRetriever()
    before = retriever.collection.count()
    generator = OllamaGenerator(GenerationConfig.from_env())
    pipeline = RAGPipeline(retriever=retriever, generator=generator)
    pipeline.check_ready()
    result = pipeline.ask("How is GPA calculated?")

    assert result["status"] in {"success", "success_with_citation_warnings"}
    assert result["answer"]
    assert result["cited_sources"]
    assert all(source["chunk_id"] and source["filename"] for source in result["cited_sources"])
    assert retriever.collection.count() == before
