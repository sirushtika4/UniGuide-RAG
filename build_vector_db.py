"""Build and validate the local University Handbook ChromaDB collection."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import chromadb

from src.vector_store import (
    COLLECTION_NAME,
    DEFAULT_DATABASE_DIR,
    DEFAULT_INPUT_FILE,
    DISTANCE_METRIC,
    EXPECTED_DIMENSION,
    IncompatibleCollectionError,
    build_collection,
    fetch_records_by_id,
    get_collection_info,
    load_embeddings,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE_DIR)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument(
        "--rebuild", action="store_true", help="Replace only this collection after typed confirmation."
    )
    args = parser.parse_args()
    allow_rebuild = False
    if args.rebuild:
        confirmation = input(
            f"This permanently replaces collection {COLLECTION_NAME!r} only. "
            f"Type {COLLECTION_NAME} to authorize: "
        )
        allow_rebuild = confirmation == COLLECTION_NAME
        if not allow_rebuild:
            print("Rebuild cancelled: collection name did not match.")
            return 2

    started = time.perf_counter()
    try:
        payload = load_embeddings(args.input)
        print(f"ChromaDB version: {chromadb.__version__}")
        print(f"Database directory: {args.database.resolve()}")
        print(f"Collection name: {COLLECTION_NAME}")
        print(f"Embedding model: {payload['model_name']}")
        print(f"Distance metric: {DISTANCE_METRIC}")
        print(f"Embedding dimension: {EXPECTED_DIMENSION}")
        print(f"Total input records: {len(payload['embeddings'])}")
        client, collection, counts = build_collection(
            args.input,
            args.database,
            args.batch_size,
            rebuild=args.rebuild,
            allow_rebuild=allow_rebuild,
        )
        print(f"Record count before insertion: {counts['before']}")
        print(f"Number inserted or updated: {counts['upserted']}")
        print(f"Record count after insertion: {counts['after']}")
        elapsed = time.perf_counter() - started
        print(f"Processing time: {elapsed:.2f} seconds")

        sample_id = payload["embeddings"][0]["chunk_id"]
        sample = fetch_records_by_id(collection, [sample_id])
        print("Sample stored record:")
        print(f"  ID: {sample['ids'][0]}")
        print(f"  Source metadata: {sample['metadatas'][0]}")
        print(f"  Document preview: {sample['documents'][0][:160]!r}")

        info = get_collection_info(collection)
        expected_ids = {record["chunk_id"] for record in payload["embeddings"]}
        stored_ids = set(collection.get(include=[])["ids"])
        print("Database validation:")
        print(f"  Collection configuration: {info['configuration']}")
        print(f"  Exact record count: {info['count'] == len(payload['embeddings'])}")
        print(f"  Stored IDs match input IDs: {stored_ids == expected_ids}")
        smoke = collection.query(
            query_embeddings=[payload["embeddings"][0]["embedding"]],
            n_results=1,
            include=["distances", "embeddings"],
        )
        stored_vector = smoke["embeddings"][0][0].tolist()
        vector_matches = all(
            abs(actual - expected) <= 1e-6
            for actual, expected in zip(stored_vector, payload["embeddings"][0]["embedding"])
        )
        smoke_ok = (
            smoke["ids"][0][0] == sample_id
            and abs(smoke["distances"][0][0]) <= 1e-5
            and vector_matches
        )
        print(
            f"  Vector-query smoke test: {smoke_ok} "
            f"(nearest ID {smoke['ids'][0][0]}, cosine distance {smoke['distances'][0][0]:.8f}, "
            f"stored vector matches input: {vector_matches})"
        )
        if not (info["count"] == len(expected_ids) and stored_ids == expected_ids and smoke_ok):
            return 1
        return 0
    except (FileNotFoundError, ValueError, IncompatibleCollectionError) as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
