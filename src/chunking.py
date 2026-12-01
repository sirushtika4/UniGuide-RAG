"""Create page-aware, overlapping chunks from extracted handbook text."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "extracted_pages.json"
OUTPUT_FILE = PROJECT_DIR / "data" / "chunks.json"


def _validate_parameters(chunk_size: int, overlap: int) -> None:
    """Reject settings that could prevent forward progress or violate size limits."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def _choose_end(text: str, start: int, limit: int) -> int:
    """Choose the best boundary no later than limit, preferring paragraph/sentence/word."""
    end = min(start + limit, len(text))
    if end == len(text):
        return end
    window = text[start:end]
    # Boundaries include their delimiter in the preceding chunk where possible.
    for pattern in (r"\n\s*\n", r"[.!?](?:[\"')\]]?)(?:\s+)", r"\s+"):
        matches = list(re.finditer(pattern, window))
        if matches:
            boundary = matches[-1].end()
            # Avoid making tiny chunks when a useful boundary is very early.
            if boundary >= max(1, int(limit * 0.5)):
                return start + boundary
    return end  # A long unbroken token must be split to honor the hard size limit.


def split_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Split text into non-empty chunks, preserving useful boundaries and overlap."""
    _validate_parameters(chunk_size, overlap)
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = _choose_end(text, start, chunk_size)
        chunk = text[start:end].strip()
        if chunk and (not chunks or chunk != chunks[-1]):
            chunks.append(chunk)
        if end >= len(text):
            break
        # Keep overlap at the start of the next chunk, but always make progress.
        next_start = max(start + 1, end - overlap)
        while next_start < end and text[next_start].isspace():
            next_start += 1
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def load_pages(input_file: Path = INPUT_FILE) -> list[dict[str, Any]]:
    """Load and minimally validate extracted page records from UTF-8 JSON."""
    try:
        with input_file.open("r", encoding="utf-8") as source:
            pages = json.load(source)
    except FileNotFoundError:
        print(f"ERROR: Input file not found: {input_file}")
        return []
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"ERROR: Invalid JSON input in {input_file}: {exc}")
        return []
    except OSError as exc:
        print(f"ERROR: Could not read {input_file}: {exc}")
        return []
    if not isinstance(pages, list):
        print("ERROR: Input JSON must contain a list of page records.")
        return []
    valid: list[dict[str, Any]] = []
    for index, page in enumerate(pages):
        if not isinstance(page, dict) or not isinstance(page.get("filename"), str) \
                or not isinstance(page.get("page_number"), int) \
                or not isinstance(page.get("text"), str):
            print(f"WARNING: Skipping invalid page record at index {index}.")
            continue
        valid.append(page)
    if not valid:
        print("WARNING: Input contains no valid page records.")
    return valid


def chunk_pages(pages: list[dict[str, Any]], chunk_size: int = DEFAULT_CHUNK_SIZE,
                overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[dict[str, Any]]:
    """Chunk each page independently and attach stable source metadata."""
    _validate_parameters(chunk_size, overlap)
    chunks: list[dict[str, Any]] = []
    for page in pages:
        filename = page["filename"]
        page_number = page["page_number"]
        seen: set[str] = set()
        chunk_index = 0
        for content in split_text(page["text"], chunk_size, overlap):
            # Deduplicate identical content within one source page without losing page context.
            if content in seen:
                continue
            seen.add(content)
            identity = f"{filename}\0{page_number}\0{chunk_index}\0{content}"
            chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            chunks.append({"chunk_id": chunk_id, "filename": filename,
                           "page_number": page_number, "chunk_index": chunk_index,
                           "text": content, "character_count": len(content)})
            chunk_index += 1
    return chunks


def save_chunks(chunks: list[dict[str, Any]], output_file: Path = OUTPUT_FILE) -> None:
    """Write chunk records as readable UTF-8 JSON."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(chunks, output, ensure_ascii=False, indent=2)
        output.write("\n")


def run_chunking(input_file: Path = INPUT_FILE, output_file: Path = OUTPUT_FILE,
                 chunk_size: int = DEFAULT_CHUNK_SIZE,
                 overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[dict[str, Any]]:
    """Build chunks and print the requested run statistics and sample records."""
    _validate_parameters(chunk_size, overlap)
    pages = load_pages(input_file)
    chunks = chunk_pages(pages, chunk_size, overlap)
    save_chunks(chunks, output_file)
    lengths = [chunk["character_count"] for chunk in chunks]
    print(f"Input pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average chunk length: {sum(lengths) / len(lengths):.1f}" if lengths else "Average chunk length: 0")
    print(f"Minimum chunk length: {min(lengths) if lengths else 0}")
    print(f"Maximum chunk length: {max(lengths) if lengths else 0}")
    print(f"Configured chunk size: {chunk_size}")
    print(f"Configured chunk overlap: {overlap}")
    print("\nFirst three chunks:")
    print(json.dumps(chunks[:3], ensure_ascii=False, indent=2))
    print(f"\nSaved chunks to: {output_file}")
    return chunks
