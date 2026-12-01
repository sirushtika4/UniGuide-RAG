# UniGuide AI - University Handbook Assistant

UniGuide AI is a planned retrieval-augmented generation (RAG) assistant that helps university students find clear answers in official university handbook PDFs. Answers will be grounded in handbook content and include source references and page numbers so students can verify the information.

## Objectives

- Make university handbook information easier to search and understand.
- Ground answers in the supplied official documents.
- Show document citations and page numbers with responses.
- Keep ingestion, retrieval, and answer generation modular.

## Technology stack

- **Python** for application and ingestion code
- **pypdf** for PDF text extraction
- **sentence-transformers** for text embeddings
- **ChromaDB** for local vector storage
- **Ollama** for local language-model generation
- **Streamlit** for the student-facing interface
- **python-dotenv** for local environment configuration
- **pytest** for automated tests

## Project structure

```text
UniGuide-RAG/
|-- data/                 # Source handbook PDFs and generated extraction JSON
|-- src/                  # Modular application code
|   |-- pdf_loader.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retrieval.py
|   `-- generation.py
|-- vector_db/             # Local ChromaDB data (excluded from Git)
|-- tests/                 # Automated tests
|-- app.py                 # Streamlit application entry point
|-- ingest.py              # PDF extraction entry point
|-- requirements.txt       # Python dependencies
|-- .gitignore
`-- README.md
```

## Current feature: PDF text extraction

The loader discovers PDFs in `data/` (including subfolders), extracts each page separately, and records the source filename, one-based page number, and cleaned text. Empty pages are skipped. Unreadable files and page errors are reported, and pages without extractable text produce an OCR advisory because they may be scanned images. OCR is not implemented.

Activate the existing virtual environment and run extraction from the project directory in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python ingest.py
```

The terminal report includes the discovered PDF count, processed page count, extracted page count, total extracted characters, and a text preview with its filename and page number. Results are written as UTF-8 JSON to `data/extracted_pages.json`. Source PDFs and generated extraction output are excluded from Git.

Run the PDF loader unit tests with:

```powershell
python -m pytest tests/test_pdf_loader.py -v
```

## Current feature: embedding generation

`src/embeddings.py` uses Sentence Transformers to create local vectors from `data/chunks.json`. The default model is `sentence-transformers/all-MiniLM-L6-v2`, which produces 384-dimensional sentence embeddings and runs on CPU by default. Embeddings are normalized to unit length, generated in batches of 32, and stored with the original chunk text and source metadata in `data/embeddings.json`. The model is downloaded by Sentence Transformers on first use and then reused from its local cache; handbook text is not sent to a paid or remote embedding API.

Run the pipeline from PowerShell with the project's environment:

```powershell
.\.venv\Scripts\Activate.ps1
python build_embeddings.py
```

The pipeline checks each chunk against the model tokenizer limit before embedding. Oversized chunks stop the run with a clear message recommending token-aware chunking; a failed run leaves any prior output intact. The reusable `embed_question(question)` function applies the same model and normalization for student questions.

## Planned features

1. Persist the generated embeddings in a local vector database.
2. Retrieve relevant handbook passages for each student question.
3. Generate concise answers grounded in retrieved passages.
4. Display source citations and page numbers in a Streamlit chat interface.
5. Expand tests to cover retrieval and answer citation behavior.

## Setup

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> Vector storage, semantic retrieval, and language-model integration are planned and have not yet been implemented.

## Token-aware chunking

Chunks use the cached fast tokenizer for `sentence-transformers/all-MiniLM-L6-v2` and its offset mappings, so chunk text is sliced from the original page rather than reconstructed from tokens. The defaults are 220 content tokens with 40 tokens of overlap. Final chunks are retokenized with special tokens included and checked against the model's 256-token limit. Paragraph, sentence and word boundaries are preferred when they fit; long paragraphs and unbroken strings are split at tokenizer boundaries. Each page is processed independently, with filename, page number, deterministic chunk ID and actual token count retained.

Current handbook run: 126 extracted pages produced 369 chunks and 369 embeddings. The largest page has 3,263 tokens and 14 pages exceed the tokenizer's 512-token warning threshold. That warning comes from reading offsets for a complete page so it can be split; whole pages are never sent to the embedding model. Before encoding, each chunk is checked with special tokens included. The maximum chunk has 222 tokens, and no chunk exceeds the model's 256-token limit. All 369 vectors have 384 finite values, are normalized, and retain their matching chunk metadata. The complete suite passes all 23 tests when the real model integration check is enabled.

Run the full suite with the cached real tokenizer and model enabled:

```powershell
$env:RUN_MODEL_INTEGRATION = "1"
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

Regenerate chunks before embeddings when the source pages or chunk settings change:

```powershell
python build_chunks.py
python build_embeddings.py
```
