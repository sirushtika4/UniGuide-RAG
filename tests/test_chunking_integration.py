"""Opt-in integration check against the cached MiniLM tokenizer and model.

Run separately with RUN_MODEL_INTEGRATION=1 to keep ordinary unit tests offline.
"""

import math
import os

import pytest

from src.chunking import (DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE,
                          MODEL_TOKEN_LIMIT, chunk_pages, load_tokenizer)
from src.embeddings import EXPECTED_DIMENSION, load_embedding_model

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_INTEGRATION") != "1",
    reason="set RUN_MODEL_INTEGRATION=1 to run the cached real-model integration check",
)


def test_cached_minilm_tokenizer_and_embedding_model() -> None:
    tokenizer = load_tokenizer()
    page_text = ("Students should consult the handbook for academic requirements. "
                 "Contact the faculty office for clarification.\n\n") * 60
    chunks = chunk_pages([{"filename": "integration.pdf", "page_number": 1,
                           "text": page_text}], tokenizer)
    assert chunks
    assert all(len(tokenizer(chunk["text"], add_special_tokens=True,
                             truncation=False)["input_ids"]) <= MODEL_TOKEN_LIMIT
               for chunk in chunks)
    assert DEFAULT_CHUNK_SIZE == 220 and DEFAULT_CHUNK_OVERLAP == 40

    model = load_embedding_model()
    vectors = model.encode([chunk["text"] for chunk in chunks[:2]], convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=False)
    assert len(vectors) == min(2, len(chunks))
    for vector in vectors:
        assert len(vector) == EXPECTED_DIMENSION
        assert all(math.isfinite(float(value)) for value in vector)
        assert math.isclose(math.sqrt(sum(float(value) ** 2 for value in vector)), 1.0,
                            rel_tol=1e-5, abs_tol=1e-5)
