"""Ask grounded questions about the University of Ruhuna handbook."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

from src.generation import GenerationConfig, GenerationError
from src.rag_pipeline import (
    DEFAULT_EXCLUDE_TABLE_OF_CONTENTS,
    DEFAULT_MIN_SIMILARITY,
    PipelineConfig,
    RAGPipeline,
)
from src.retrieval import RetrievalError


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _parser() -> argparse.ArgumentParser:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="Ask one question; omit to start interactive mode.")
    parser.add_argument("--model", help="Override the configured local Ollama model.")
    parser.add_argument("--top-k", type=int, default=int(os.getenv("UNIGUIDE_TOP_K", "5")))
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=float(os.getenv("UNIGUIDE_MIN_SIMILARITY", str(DEFAULT_MIN_SIMILARITY))),
        help="Evaluated cosine-similarity filter (default 0.35).",
    )
    parser.add_argument(
        "--no-min-similarity",
        action="store_true",
        help="Disable the minimum similarity filter.",
    )
    parser.add_argument("--temperature", type=float, help="Override Ollama temperature.")
    parser.add_argument("--context-window", type=int, help="Override Ollama context window.")
    parser.add_argument("--max-output-tokens", type=int, help="Override generated token limit.")
    parser.add_argument("--timeout", type=float, help="Override Ollama timeout in seconds.")
    toc = parser.add_mutually_exclusive_group()
    toc.add_argument("--exclude-toc", dest="exclude_toc", action="store_true")
    toc.add_argument("--include-toc", dest="exclude_toc", action="store_false")
    parser.set_defaults(
        exclude_toc=_env_bool("UNIGUIDE_EXCLUDE_TOC", DEFAULT_EXCLUDE_TABLE_OF_CONTENTS)
    )
    parser.add_argument("--show-context", action="store_true", help="Print complete included passages.")
    parser.add_argument(
        "--no-search-only-fallback",
        action="store_true",
        help="Do not print retrieved passages if generation fails.",
    )
    return parser


def _page_label(source: Mapping[str, Any]) -> str:
    pdf_page = source.get("pdf_page_number", source.get("page_number"))
    printed = source.get("printed_page_number")
    label = f"PDF page {pdf_page}" if pdf_page is not None else "PDF page unavailable"
    if printed is not None:
        label += f", printed handbook page {printed}"
    return label


def _print_passages(passages: Sequence[Mapping[str, Any]], *, label: str) -> None:
    print(f"\n{label}")
    for source in passages:
        source_id = source.get("source_id")
        prefix = f"[{source_id}] " if source_id else ""
        print(
            f"\n{prefix}{source.get('filename') or 'Unknown source'} — {_page_label(source)}\n"
            f"Chunk ID: {source.get('chunk_id', 'unknown')}\n{source.get('text', '').strip()}"
        )


def _print_result(result: dict[str, Any], *, show_context: bool = False) -> None:
    print(f"\nQuestion: {result['question']}")
    if result["status"] in {"success", "success_with_citation_warnings"}:
        print(f"Answer ({result['model_name']}):\n{result['answer']}")
        if result["cited_sources"]:
            print("\nCited handbook sources:")
            for source in result["cited_sources"]:
                print(
                    f"  [{source['source_id']}] {source.get('filename') or 'Unknown source'}, "
                    f"{_page_label(source)}, chunk {source.get('chunk_id', 'unknown')}"
                )
        if not result["citation_ids_valid"]:
            print("\nWarning: one or more fabricated citation identifiers were removed.")
        if not result["citation_coverage"]:
            print("\nWarning: the answer did not include a validated source citation.")
        if result["citation_support"] == "not_automatically_verified":
            print("Citation IDs were checked; factual support still requires source review.")
    elif result["status"] == "no_evidence":
        print(result["answer"])
    else:
        print(f"Status: {result['status']}")
        if result.get("error"):
            print(f"Error: {result['error']}")
        if result.get("fallback_label"):
            _print_passages(result["fallback_passages"], label=result["fallback_label"])

    times = result["times"]
    print("\nPerformance:")
    print(f"  Embedding model initialization: {times['embedding_model_initialization_seconds']:.3f}s")
    print(f"  Query embedding: {times['query_embedding_seconds']:.3f}s")
    print(f"  Database retrieval: {times['database_retrieval_seconds']:.3f}s")
    print(f"  Prompt construction: {times['prompt_construction_seconds']:.3f}s")
    print(f"  Prompt token accounting: {times['prompt_token_counting_seconds']:.3f}s")
    print(f"  LLM generation: {times['llm_generation_seconds']:.3f}s")
    print(f"  Total response: {times['total_response_seconds']:.3f}s")
    print(
        f"  Chunks retrieved/in context/cited: {result['num_retrieved_chunks']}/"
        f"{result['num_context_chunks']}/{result['num_cited_sources']}"
    )
    token_label = "estimated upper bound" if result["prompt_tokens_estimated"] else "Ollama count"
    print(f"  Prompt tokens ({token_label}): {result['prompt_tokens']}")
    print(f"  Output tokens (Ollama): {result['output_tokens']}")
    if result["model_load_time_seconds"] is not None:
        print(f"  Ollama model load time: {result['model_load_time_seconds']:.3f}s")
    for warning in result.get("citation_warnings", []):
        print(f"  Citation warning: {warning}")
    if show_context:
        _print_passages(result.get("context_passages", []), label="Retrieved context included in the prompt:")


def _make_pipeline(args: argparse.Namespace) -> RAGPipeline:
    generation_config = GenerationConfig.from_env()
    overrides: dict[str, Any] = {}
    if args.model:
        overrides["model"] = args.model
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    if args.context_window is not None:
        overrides["context_window"] = args.context_window
    if args.max_output_tokens is not None:
        overrides["max_output_tokens"] = args.max_output_tokens
    if args.timeout is not None:
        overrides["timeout_seconds"] = args.timeout
    if overrides:
        generation_config = replace(generation_config, **overrides)

    pipeline_config = PipelineConfig(
        top_k=args.top_k,
        min_similarity=None if args.no_min_similarity else args.min_similarity,
        exclude_table_of_contents=args.exclude_toc,
        context_window=generation_config.context_window,
        max_output_tokens=generation_config.max_output_tokens,
    )
    return RAGPipeline(
        config=pipeline_config,
        generation_config=generation_config,
        search_only_fallback=not args.no_search_only_fallback,
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args()
    try:
        pipeline = _make_pipeline(args)
        print("UniGuide AI — University of Ruhuna Faculty of Engineering Handbook Assistant")
        readiness = pipeline.check_ready()
        print(f"Local Ollama ready: {readiness['model_name']}")
    except (GenerationError, RetrievalError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: Could not initialize the handbook assistant: {exc}", file=sys.stderr)
        return 2

    if args.question is not None:
        result = pipeline.ask(args.question)
        _print_result(result, show_context=args.show_context)
        return 0 if result["status"] in {"success", "success_with_citation_warnings", "no_evidence"} else 2

    print("Ask a handbook question. Enter 'q', 'exit', or 'quit' to stop.")
    while True:
        try:
            question = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0
        if question.strip().casefold() in {"q", "exit", "quit"}:
            print("Goodbye.")
            return 0
        result = pipeline.ask(question)
        _print_result(result, show_context=args.show_context)


if __name__ == "__main__":
    raise SystemExit(main())
