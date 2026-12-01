"""Build local embeddings for the handbook chunks."""

from src.embeddings import run_embedding_pipeline


if __name__ == "__main__":
    try:
        run_embedding_pipeline()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
