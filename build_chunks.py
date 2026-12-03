"""Build token-aware page chunks for the handbook."""

import argparse

from src.chunking import (DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE,
                          DEFAULT_MODEL_NAME, MODEL_TOKEN_LIMIT, run_chunking)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help="maximum content tokens per chunk (default: 220)")
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
                        help="overlapping tokens between chunks (default: 40)")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME,
                        help="Sentence Transformers model tokenizer")
    parser.add_argument("--token-limit", type=int, default=MODEL_TOKEN_LIMIT,
                        help="maximum tokens including special tokens (default: 256)")
    args = parser.parse_args()
    try:
        run_chunking(model_name=args.model, chunk_size=args.chunk_size,
                     overlap=args.overlap, token_limit=args.token_limit)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
