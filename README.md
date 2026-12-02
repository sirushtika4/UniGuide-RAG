# UniGuide AI - University Handbook Assistant

UniGuide AI is a retrieval-augmented assistant for official university handbook PDFs. The project keeps document ingestion, chunking, embeddings, vector storage, retrieval, answer generation, and the interface as separate stages.

## Technology stack

- Python, pypdf, sentence-transformers, ChromaDB, Ollama, Streamlit, python-dotenv, and pytest

## Project structure

```text
UniGuide-RAG/
|-- data/                 # PDFs and generated JSON (Git-ignored)
|-- src/                  # Extraction, chunking, embeddings, vector store, retrieval, generation
|-- vector_db/            # Local persistent ChromaDB data (Git-ignored)
|-- tests/                # Isolated automated tests
|-- build_vector_db.py    # ChromaDB build and validation report
|-- search_handbook.py    # Interactive and one-shot local semantic search
|-- ingest.py             # PDF extraction entry point
|-- requirements.txt
`-- README.md
```

## Current pipeline results

The source is the University of Ruhuna Faculty of Engineering Student Handbook 2023/2024. Extraction produced 126 pages and 209,353 characters. Token-aware chunking produced 369 chunks, with 220 content tokens and 40-token overlap; the maximum final token count was 222 with no oversized chunks.

Embeddings use `sentence-transformers/all-MiniLM-L6-v2`: 369 normalized vectors with 384 dimensions, stored in `data/embeddings.json`. The vector database uses those vectors directly and does not regenerate embeddings or send handbook content to an external service.

The full extraction-to-storage pipeline was rerun successfully: 126 pages and 209,353 characters extracted; 369 chunks generated with 220 content-token target and 40-token overlap (maximum final count 222); 369 normalized, 384-dimensional embeddings generated; and 369 records upserted to ChromaDB with exact input-ID equality.

## PDF extraction

The loader discovers PDFs in `data/` and subfolders, extracts page text, and records source filename and one-based page number. Empty pages are skipped; unreadable files and pages are reported. Pages without extractable text produce an OCR advisory. OCR is not implemented.

```powershell
.\.venv\Scripts\Activate.ps1
python ingest.py
```

Extraction output is saved to `data/extracted_pages.json`.

## Step 5: ChromaDB vector store

`src/vector_store.py` validates the full input before opening or changing the database. It uses `PersistentClient` at project-relative `vector_db/`, with collection `university_handbook` and cosine distance. Original chunk IDs become record IDs, original text is stored in the documents field, and filename, page number, chunk index, character count, and token count are preserved as metadata. The default upsert batch size is 100. Collection metadata records the embedding model, dimension, and normalization configuration.

Repeated builds are idempotent. The script checks the final record count and exact ID set, and reports incompatible collection configuration, model changes, and stale IDs. To rebuild only the intended collection, pass `--rebuild` and type `university_handbook` at the confirmation prompt:

```powershell
python build_vector_db.py
python build_vector_db.py --batch-size 100
python build_vector_db.py --rebuild
```

The build report shows ChromaDB version, database path, collection setup, input and stored counts, processing time, sample source metadata, and a nearest-vector query smoke test. The expected corpus has 369 records. ChromaDB data, generated JSON, model caches, and temporary test files are excluded from Git; `vector_db/.gitkeep` is retained.

## Step 6: semantic search and retrieval

`src/retrieval.py` opens the existing persistent collection read-only, verifies the MiniLM model, 384 dimensions, normalized-vector setting, and cosine distance, then embeds each student question with the existing `embed_question` function. The retriever uses `query_embeddings`, sorts by cosine distance, and returns the original chunk text and source metadata. Cosine similarity is `1 - distance`; it is a ranking score, not a probability or an answer-confidence claim.

The model loads lazily once per process and is cached for later interactive questions. Retrieval requests the cached local model only (`local_files_only=True`). ChromaDB anonymized telemetry is disabled in the shared persistent-client factory. Top-K defaults to 5 and is capped to the available record count. A minimum similarity threshold can be supplied for experiments, but is disabled by default.

```powershell
python search_handbook.py
python search_handbook.py --question "How is GPA calculated?" --top-k 5
python search_handbook.py --question "What are the examination regulations?" --top-k 3
python search_handbook.py --question "What are the graduation requirements?" --top-k 5 --min-similarity 0.4
python search_handbook.py --question "How is GPA calculated?" --show-context
```

Interactive mode accepts multiple questions and exits on `q`, `exit`, or `quit`. Empty, punctuation-only, and clearly meaningless queries are rejected while short academic queries such as `GPA` remain valid. `--exclude-toc` optionally omits chunks on verified contents PDF pages 4–8; this is a query-time filter and never deletes database records. `--show-context` prints complete retrieved passages with stable chunk IDs, original filenames, PDF pages, and printed handbook pages when identified. These two page number systems are reported separately. Missing databases or collections are reported; search never creates or modifies the database. Model initialization time and per-query embedding time are reported separately, and the loaded model is reused for later interactive queries.

### Manual retrieval evaluation

The local read-only evaluation covered the eight requested questions plus misspelled student queries. It compared Top-K 3, 5, and 10; minimum similarities 0.30, 0.35, 0.40, and 0.45; and retrieval with and without contents exclusion. It is saved in `reports/retrieval_evaluation.md`; it contains handbook excerpts, is Git-ignored, and should not be published without a content review.

Manual labels covered seven answerable questions (the stock-market question has no handbook answer). At K=5, excluding contents changed Hit Rate from 1.000 to 1.000, Precision from 0.457 to 0.543, MRR from 0.821 to 0.905, and Recall from 0.543 to 0.614. The filter materially improved attendance and credits rankings, while no single threshold was safe across the labelled questions: 0.40 and 0.45 dropped a relevant failure-module result. Therefore no minimum threshold is selected as the default. The unrelated stock-market query's best similarity was 0.1881 with contents included and produced no result at the tested 0.40 threshold. Similarity is not calibrated confidence; callers should use the evaluated optional contents exclusion and inspect the supporting passages.

## Tests

```powershell
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

Vector-store tests use temporary databases and include a separate-process persistence check. The suite includes chunking, embedding, PDF extraction, and vector-store unit tests. The cached tokenizer and real MiniLM model integration test is opt-in; enable it for the full suite in PowerShell with:

```powershell
$env:RUN_MODEL_INTEGRATION = "1"
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

Verified on Python 3.14.5 with ChromaDB 1.5.9: **61 passed**, including the cached real MiniLM tokenizer/embedding check and production retrieval integration check, with `RUN_MODEL_INTEGRATION=1`. Step 6 retrieval unit tests use isolated temporary databases; the real retrieval integration test only reads and queries the production collection. Retrieval validates cosine space through the collection's persisted `hnsw:space` metadata, avoiding ChromaDB's legacy configuration warning on each search. The production collection remained at 369 records after retrieval evaluation.

ChromaDB still emits a telemetry deprecation warning because it calls `asyncio.iscoroutinefunction`, deprecated in Python 3.14 and scheduled for removal in Python 3.16. Two legacy embedding-function configuration warnings remain in the existing vector-store persistence test. No dependency changes were needed.

The Step 3/4 tests were missing because `feature/vector-database` branches directly from `main`; `feature/text-chunking` and `feature/embeddings` are parallel branches in the Git history. The previous chunking and embedding implementations and test modules were restored from commit `82a26f2` (`feature/embeddings`) into the working tree. The ChromaDB implementation was preserved.

## Next stages

Grounded LLM answer generation and the Streamlit chat interface are future stages. No chatbot or LLM integration is implemented by Step 6.

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
