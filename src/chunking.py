"""Create page-aware chunks whose token counts fit the embedding model."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 220  # Content tokens; special tokens are counted separately.
DEFAULT_CHUNK_OVERLAP = 40
MODEL_TOKEN_LIMIT = 256
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "extracted_pages.json"
OUTPUT_FILE = PROJECT_DIR / "data" / "chunks.json"


def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load the cached model tokenizer without downloading weights unnecessarily."""
    os.environ.setdefault("HF_HOME", str(PROJECT_DIR / ".cache" / "huggingface"))
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)
    except ImportError as exc:
        raise RuntimeError("transformers is required for token-aware chunking.") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not load cached tokenizer '{model_name}': {exc}") from exc
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("A fast tokenizer with offset mappings is required.")
    return tokenizer


def load_pages(input_file: Path = INPUT_FILE) -> list[dict[str, Any]]:
    """Load extracted page records and reject malformed JSON or records."""
    try:
        with input_file.open("r", encoding="utf-8") as handle:
            pages = json.load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Extracted pages file not found: {input_file}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {input_file}: {exc}") from exc
    if not isinstance(pages, list):
        raise ValueError("Extracted pages JSON must contain a list.")
    valid = []
    for index, page in enumerate(pages):
        if (not isinstance(page, dict) or not isinstance(page.get("filename"), str)
                or not isinstance(page.get("page_number"), int)
                or not isinstance(page.get("text"), str)):
            raise ValueError(f"Invalid page record at index {index}.")
        valid.append(page)
    return valid


def _tokens(tokenizer: Any, text: str, special_tokens: bool = True) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=special_tokens, truncation=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def _offsets(tokenizer: Any, text: str) -> list[tuple[int, int]]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True)
    offsets = encoded["offset_mapping"] if isinstance(encoded, dict) else encoded.offset_mapping
    if offsets and isinstance(offsets[0][0], (list, tuple)):
        offsets = offsets[0]
    return [(int(start), int(end)) for start, end in offsets if end > start]


def _best_boundary(text: str, start: int, end: int) -> int:
    """Choose a late paragraph, sentence or word boundary inside a token window."""
    window = text[start:end]
    minimum = max(1, len(window) // 2)
    for pattern in (r"\n\s*\n", r"[.!?][\"')\]]?\s+", r"\s+"):
        matches = list(re.finditer(pattern, window))
        for match in reversed(matches):
            if match.end() >= minimum:
                return start + match.end()
    return end


def split_text(text: str, tokenizer: Any, chunk_size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_CHUNK_OVERLAP,
               token_limit: int = MODEL_TOKEN_LIMIT) -> list[tuple[str, int]]:
    """Split text by tokenizer offsets, returning original substrings and actual token counts."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive content-token count")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    if not isinstance(token_limit, int) or token_limit <= 0:
        raise ValueError("token_limit must be a positive integer")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    offsets = _offsets(tokenizer, text)
    if not offsets:
        return []
    special_count = len(_tokens(tokenizer, "", special_tokens=True))
    budget = min(chunk_size, token_limit - special_count)
    if budget <= 0:
        raise ValueError("Token limit leaves no room for content tokens")

    result: list[tuple[str, int]] = []
    start_token = 0
    previous_text = ""
    while start_token < len(offsets):
        proposed_end = min(start_token + budget, len(offsets))
        start_char = offsets[start_token][0]
        proposed_char_end = offsets[proposed_end - 1][1]
        end_token = proposed_end
        # Keep all remaining text when it fits. Only seek a prose boundary when
        # the token window actually needs to be cut; short pages stay one chunk.
        if proposed_end < len(offsets):
            boundary = _best_boundary(text, start_char, proposed_char_end)
            if boundary < proposed_char_end:
                candidates = [i + 1 for i in range(start_token, proposed_end)
                              if offsets[i][1] <= boundary]
                if candidates and candidates[-1] - start_token >= max(1, budget // 2):
                    end_token = candidates[-1]

        while end_token > start_token:
            char_start = offsets[start_token][0]
            char_end = offsets[end_token - 1][1]
            part = text[char_start:char_end].strip()
            if part:
                count = len(_tokens(tokenizer, part, special_tokens=True))
                if count <= token_limit and count - special_count <= chunk_size:
                    break
            end_token -= 1
        if end_token <= start_token:
            # A single tokenizer token itself should always fit the model's limit.
            raise ValueError("Unable to create a non-empty chunk within the token limit")
        char_start, char_end = offsets[start_token][0], offsets[end_token - 1][1]
        part = text[char_start:char_end].strip()
        count = len(_tokens(tokenizer, part, special_tokens=True))
        if part and part != previous_text:
            result.append((part, count))
            previous_text = part
        if end_token >= len(offsets):
            break
        # Token overlap is measured in original full-page token offsets.
        actual_chunk_tokens = end_token - start_token
        effective_overlap = min(overlap, max(0, actual_chunk_tokens - 1))
        next_start = max(start_token + 1, end_token - effective_overlap)
        start_token = next_start
    return result


def chunk_pages(pages: list[dict[str, Any]], tokenizer: Any,
                chunk_size: int = DEFAULT_CHUNK_SIZE,
                overlap: int = DEFAULT_CHUNK_OVERLAP,
                token_limit: int = MODEL_TOKEN_LIMIT) -> list[dict[str, Any]]:
    """Chunk pages independently while retaining deterministic page provenance."""
    output: list[dict[str, Any]] = []
    for page in pages:
        seen: set[str] = set()
        page_chunks = split_text(page["text"], tokenizer, chunk_size, overlap, token_limit)
        for chunk_index, (text, token_count) in enumerate(page_chunks):
            if text in seen:
                continue
            seen.add(text)
            identity = f"{page['filename']}\0{page['page_number']}\0{chunk_index}\0{text}"
            output.append({
                "chunk_id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                "filename": page["filename"],
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "text": text,
                "character_count": len(text),
                "token_count": token_count,
            })
    return output


def save_chunks(chunks: list[dict[str, Any]], output_file: Path = OUTPUT_FILE) -> None:
    """Save chunk records using readable UTF-8 JSON."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(chunks, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def run_chunking(input_file: Path = INPUT_FILE, output_file: Path = OUTPUT_FILE,
                 model_name: str = DEFAULT_MODEL_NAME, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 overlap: int = DEFAULT_CHUNK_OVERLAP,
                 token_limit: int = MODEL_TOKEN_LIMIT) -> list[dict[str, Any]]:
    """Tokenize, chunk, validate all output chunks, save and report statistics."""
    started = time.perf_counter()
    pages = load_pages(input_file)
    tokenizer = load_tokenizer(model_name)
    chunks = chunk_pages(pages, tokenizer, chunk_size, overlap, token_limit)
    invalid = [chunk for chunk in chunks
               if len(_tokens(tokenizer, chunk["text"], True)) > token_limit
               or len(_tokens(tokenizer, chunk["text"], True)) != chunk["token_count"]]
    if invalid:
        raise RuntimeError(f"Final tokenizer validation failed for {len(invalid)} chunks")
    save_chunks(chunks, output_file)
    counts = [chunk["token_count"] for chunk in chunks]
    print(f"Model tokenizer: {model_name}")
    print(f"Input pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Configured content-token size: {chunk_size}")
    print(f"Configured token overlap: {overlap}")
    print(f"Model token limit (including special tokens): {token_limit}")
    print(f"Maximum final token count: {max(counts, default=0)}")
    print(f"Oversized chunks: 0")
    print(f"Processing time: {time.perf_counter() - started:.2f} seconds")
    print(f"Saved chunks to: {output_file}")
    return chunks
