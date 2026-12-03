"""Search handbook passages locally with semantic retrieval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from src.retrieval import (
    DEFAULT_TOP_K,
    HandbookRetriever,
    RetrievalError,
    build_context,
)
from src.vector_store import DEFAULT_DATABASE_DIR


PREVIEW_LENGTH = 320


def _print_result(result: dict[str, Any], show_context: bool = False) -> None:
    print(f"\nQuestion: {result['question']}")
    print(f"Embedding model: {result['embedding_model']}")
    print(f"Database collection: {result['collection_name']}")
    print(f"Available records: {result['available_records']}")
    if result.get("exclude_table_of_contents"):
        print(f"Table-of-contents chunks excluded: {result['excluded_toc_records']}")
        print(f"Searchable records after exclusion: {result['searchable_records']}")
    print(f"Retrieved results: {result['retrieved_count']}")
    print(f"Model initialization time: {result['model_initialization_time_seconds']:.4f} seconds")
    print(f"Query embedding time: {result['embedding_time_seconds']:.4f} seconds")
    print(f"Database retrieval time: {result['retrieval_time_seconds']:.4f} seconds")
    print(f"Total query processing time: {result['total_time_seconds']:.4f} seconds")

    for item in result["results"]:
        printed_page = item.get("printed_page_number")
        printed_label = (
            f"printed handbook page {printed_page}"
            if printed_page is not None
            else "printed handbook page unavailable in chunk"
        )
        print(
            f"\nRank {item['rank']} — {item['filename']}, "
            f"PDF page {item['pdf_page_number']}, {printed_label}"
        )
        print(f"  Chunk: {item['chunk_id']} (index {item['chunk_index']})")
        print(
            f"  Cosine distance: {item['cosine_distance']:.6f}; "
            f"cosine similarity: {item['cosine_similarity']:.6f}"
        )
        preview = item["text"].strip().replace("\n", " ")
        if len(preview) > PREVIEW_LENGTH:
            preview = preview[:PREVIEW_LENGTH].rstrip() + "..."
        print(f"  Preview: {preview}")

    if show_context:
        print("\nComplete context for a future LLM:")
        print(build_context(result["results"]))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="Student question; omit to start interactive mode.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Maximum passages to retrieve.")
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Optional minimum cosine similarity in [-1, 1]; disabled by default.",
    )
    parser.add_argument(
        "--show-context", action="store_true", help="Print the complete formatted retrieved context."
    )
    parser.add_argument(
        "--exclude-toc",
        action="store_true",
        help="Exclude chunks on the identified handbook contents pages (PDF pages 4–8).",
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_DIR, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    # Handbook text can include symbols (for example, summation notation) that
    # are not representable in the default Windows console code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args()
    try:
        retriever = HandbookRetriever(database_dir=args.database)
    except RetrievalError as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.question is not None:
        try:
            _print_result(
                retriever.search(
                    args.question,
                    top_k=args.top_k,
                    min_similarity=args.min_similarity,
                    exclude_table_of_contents=args.exclude_toc,
                ),
                show_context=args.show_context,
            )
            return 0
        except (RetrievalError, ValueError) as exc:
            print(f"ERROR: {exc}")
            return 2

    print("RuhEng AI handbook semantic search. Enter 'q', 'exit', or 'quit' to stop.")
    while True:
        try:
            question = input("\nQuestion: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0
        if question.strip().lower() in {"q", "exit", "quit"}:
            print("Goodbye.")
            return 0
        try:
            result = retriever.search(
                question,
                top_k=args.top_k,
                min_similarity=args.min_similarity,
                exclude_table_of_contents=args.exclude_toc,
            )
            _print_result(result, show_context=args.show_context)
        except (RetrievalError, ValueError) as exc:
            print(f"ERROR: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
