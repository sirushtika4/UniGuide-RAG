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

## Tests

```powershell
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

Vector-store tests use temporary databases and include a separate-process persistence check. The suite includes chunking, embedding, PDF extraction, and vector-store unit tests. The cached tokenizer and real MiniLM model integration test is opt-in; enable it for the full suite in PowerShell with:

```powershell
$env:RUN_MODEL_INTEGRATION = "1"
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

Verified on Python 3.14.5 with ChromaDB 1.5.9: **35 passed**, including the real-model integration test. Three deprecation warnings originate in ChromaDB: its telemetry currently calls `asyncio.iscoroutinefunction`, deprecated in Python 3.14 and scheduled for removal in Python 3.16; two additional warnings come from loading ChromaDB's legacy embedding-function configuration during persistence tests. No dependency changes were needed.

The Step 3/4 tests were missing because `feature/vector-database` branches directly from `main`; `feature/text-chunking` and `feature/embeddings` are parallel branches in the Git history. The previous chunking and embedding implementations and test modules were restored from commit `82a26f2` (`feature/embeddings`) into the working tree. The ChromaDB implementation was preserved.

## Next stages

Semantic retrieval for student questions, grounded LLM answer generation, and the Streamlit chat interface are future stages. No chatbot or LLM integration is implemented by Step 5.

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
