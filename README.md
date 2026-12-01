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

## Current feature: text chunking

`src/chunking.py` reads page records from `data/extracted_pages.json` and chunks each page independently, so every result retains the correct source page. It prefers paragraph boundaries, then sentence boundaries, then word boundaries; exceptionally long unbroken text is split at the configured hard limit. Chunks overlap by default to preserve context across adjacent passages. Defaults are 800 characters per chunk and 150 characters of overlap, and both settings can be changed through `run_chunking`.

Run chunking independently from the project directory in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python build_chunks.py
```

The script writes UTF-8 JSON to `data/chunks.json`, reports page and chunk length statistics, and previews the first three chunk records. Generated chunks are excluded from Git. Run the full test suite with the project's local temporary directory:

```powershell
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

## Planned features

1. Split extracted text into useful, overlapping chunks.
2. Embed chunks and persist them in a local vector database.
3. Retrieve relevant handbook passages for each student question.
4. Generate concise answers grounded in retrieved passages.
5. Display source citations and page numbers in a Streamlit chat interface.
6. Expand tests to cover retrieval and answer citation behavior.

## Setup

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> Embeddings, vector storage, and language-model integration are planned and have not yet been implemented.
