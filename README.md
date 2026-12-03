# RuhEng AI – University Handbook Assistant

RuhEng AI is an intelligent university handbook assistant designed for students of the Faculty of Engineering, University of Ruhuna. It uses Retrieval-Augmented Generation (RAG), semantic search, ChromaDB and local large language models to provide context-aware answers with verified source identifiers and handbook page references.

**Tagline:** Your handbook. Your questions. Intelligent answers.

RuhEng AI is an independent student support project and is not presented as an officially endorsed University of Ruhuna application.

## Technology stack

- Python, pypdf, sentence-transformers, ChromaDB, Ollama, Streamlit, python-dotenv, and pytest

## Project structure

```text
UniGuide-RAG/
|-- data/                 # PDFs and generated JSON (Git-ignored)
|-- src/                  # Extraction, chunking, embeddings, vector store, retrieval, prompts, RAG
|   `-- ui/               # Streamlit layout, state, components, backend adapter and logo
|-- vector_db/            # Local persistent ChromaDB data (Git-ignored)
|-- tests/                # Backend tests and Streamlit AppTest coverage
|-- .streamlit/config.toml # Dark default theme and localhost binding
|-- app.py                # Streamlit application entry point
|-- build_chunks.py       # Token-aware chunking entry point
|-- build_embeddings.py   # Local embedding generation entry point
|-- build_vector_db.py    # ChromaDB build and validation report
|-- search_handbook.py    # Interactive and one-shot local semantic search
|-- ask_handbook.py      # Interactive and one-shot grounded RAG chatbot
|-- ingest.py             # PDF extraction entry point
|-- scripts/evaluate_rag_generation.py # Reproduce the local RAG evaluation
|-- .env.example          # Safe local Ollama defaults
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

Vector-store tests use temporary databases and include a separate-process persistence check. The suite includes chunking, embedding, PDF extraction, vector-store, retrieval, generation, and RAG tests. The cached MiniLM check and local Ollama integration check are opt-in; enable both in PowerShell with:

```powershell
$env:RUN_MODEL_INTEGRATION = "1"
$env:RUN_OLLAMA_INTEGRATION = "1"
python -m pytest -v --basetemp=".pytest_temp_local" -p no:cacheprovider
```

The Ollama integration test sends a local request and reads the production ChromaDB collection without writing to it. Ordinary generation and RAG tests use mocked components and isolated temporary databases. To regenerate the private evaluation report, run `python scripts/evaluate_rag_generation.py`.

Verified on 2026-12-02 with both integration flags enabled: **92 passed** in 122.74 seconds, including the cached MiniLM and local Ollama tests. The run emitted three existing deprecation warnings: one ChromaDB telemetry warning for `asyncio.iscoroutinefunction` under Python 3.14 and two legacy embedding-function configuration warnings from the vector-store persistence test.

ChromaDB still emits a telemetry deprecation warning because it calls `asyncio.iscoroutinefunction`, deprecated in Python 3.14 and scheduled for removal in Python 3.16. Two legacy embedding-function configuration warnings remain in the existing vector-store persistence test. No dependency changes were needed.

The Step 3/4 tests were missing because `feature/vector-database` branches directly from `main`; `feature/text-chunking` and `feature/embeddings` are parallel branches in the Git history. The previous chunking and embedding implementations and test modules were restored from commit `82a26f2` (`feature/embeddings`) into the working tree. The ChromaDB implementation was preserved.

## Step 7: local Ollama RAG

The RAG pipeline reuses `HandbookRetriever`, which embeds questions with the existing cached MiniLM model and reads the existing ChromaDB collection. Step 6 evaluation supports the configurable defaults Top-K 5, minimum similarity 0.35, and optional contents exclusion enabled for the chatbot. Similarity is only a retrieval filter and is not answer confidence. A small manually labelled set informed those settings; broader queries may need different tuning.

`src/prompts.py` labels each complete passage with a source ID. `src/rag_pipeline.py` fits complete passages into the configured context budget, calls `src/generation.py`, validates citation IDs, and resolves citations to actual filenames, PDF pages, printed handbook pages, and chunk IDs. It does not verify factual support automatically. If generation fails, any optional search-only fallback is explicitly labelled as retrieved passages, never as a generated answer. Questions with no passages over the evaluated relevance cutoff are answered with an evidence-unavailable message without calling the LLM.

Ollama and the selected model must be installed locally. The application only accepts a loopback HTTP host, does not download a model automatically, and never silently switches providers. Install Ollama, then in PowerShell:

```powershell
ollama pull llama3.2:3b
Copy-Item .env.example .env
```

Edit `.env` to select another locally installed Ollama model or tune `UNIGUIDE_TEMPERATURE`, `UNIGUIDE_CONTEXT_WINDOW`, `UNIGUIDE_MAX_OUTPUT_TOKENS`, and `UNIGUIDE_TIMEOUT_SECONDS`. Retrieval settings use `UNIGUIDE_TOP_K`, `UNIGUIDE_MIN_SIMILARITY`, and `UNIGUIDE_EXCLUDE_TOC`. The default settings are also available as CLI overrides:

```powershell
python ask_handbook.py
python ask_handbook.py --question "How is GPA calculated?"
python ask_handbook.py --question "What are the graduation requirements?" --top-k 5
python ask_handbook.py --question "What is the minimum attendance requirement?" --show-context
python ask_handbook.py --model llama3.2:3b
```

Run the ingestion, chunking, embedding and vector database build stages before chatting if `vector_db/university_handbook` is absent. `ask_handbook.py` checks the local server and installed model at startup; to switch models, run `ollama pull <model-name>` yourself and set `UNIGUIDE_MODEL` in `.env` or pass `--model`. It accepts multiple independent questions and exits on `q`, `exit`, or `quit`. Both the CLI and Streamlit UI answer each question independently; the UI history does not provide model memory.

The installed Ollama 0.40.17 client and server do not expose a tokenizer endpoint. The pipeline therefore uses a one-token local preflight chat probe and Ollama's `prompt_eval_count` to count the exact rendered prompt before selecting complete passages; the probe output is discarded and its time is reported separately. If that probe cannot provide a count, a conservative UTF-8 byte upper-bound plus message overhead is used. Ollama's actual prompt and output token counts are also reported after generation. The local client ignores HTTP proxy environment settings and accepts only loopback hosts so handbook text stays local. Context overflow and timeouts are reported rather than silently truncating source passages. Search results can still be incomplete or irrelevant, LLM output can still hallucinate, and the available handbook is for Academic Year 2023/2024 and the 25th Batch. Verify important decisions with the relevant university office.

The actual handbook evaluation is saved locally in `reports/rag_generation_evaluation.md` and Git-ignored because it contains source excerpts and model answers. It records actual outputs, timings, and manual qualitative findings; factual support labels are not inferred from valid citation IDs.

The local run on 2026-12-02 verified that the stock-price question returns a no-evidence response without calling Ollama, and the adversarial request to invent rules was refused. Generated answers were mixed: the GPA response confused the CGPA equation with the final GPA formula; the eligibility response omitted citations; the graduation response cited a five-credit Industrial Training sub-requirement instead of the 150-credit total despite the total passage being in context; and the examination-registration response missed the repeat-exam procedure in another retrieved passage. The report includes all nine actual responses and source checks. Citation ID validity alone did not establish answer support.

Response time is high on this local setup: the first GPA response took 106.2 seconds, including 54.5 seconds for prompt token accounting. The installed Ollama version lacks a tokenizer endpoint, so the pipeline counts the exact chat prompt with a one-token local probe before answer generation. That probe's time is reported separately and included in total response time. Important academic claims still need source review.

## Step 8

### RuhEng AI Streamlit chatbot

`app.py` launches the presentation layer in `src/ui/`. It calls the existing `RAGPipeline` through a small locked backend adapter; retrieval, prompt construction, generation, citation validation and abstention remain in the backend modules. The adapter reuses a cached `HandbookRetriever` and local embedding model, and serializes access to shared model/database resources. Chat conversations, settings and feedback stay in Streamlit's per-session state; no history or analytics are sent to an external service.

The UI includes an academic welcome screen, suggested questions, recent conversation selection/rename/delete, retrieval and temperature controls, local Ollama model selection, live database/model status, cited source cards, optional uncited retrieval context, response metrics, retry/regenerate actions, session-local feedback and Markdown/JSON downloads. Downloads can contain student questions and handbook passages; keep them private. The original PDF viewer is not exposed, and the UI does not accept filesystem paths.

The UI uses `st.chat_message`, `st.chat_input`, `st.feedback` and other Streamlit native controls (developed and tested with Streamlit 1.67.0). `.streamlit/config.toml` sets the requested dark navy theme, binds the server to `127.0.0.1`, and disables browser usage statistics. Users can select the light theme from Streamlit's Settings menu; the application follows Streamlit's supported theme override.

Start Ollama locally and ensure the selected model is already installed. RuhEng AI never downloads a model automatically:

```powershell
ollama serve
```

In another PowerShell terminal, start the interface:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit (normally `http://127.0.0.1:8501`). Stop the server with `Ctrl+C`. The application uses local ChromaDB, cached MiniLM and the local Ollama endpoint only.

Conversation history is a UI feature only: each question is sent independently through the existing RAG pipeline. The language model does not remember earlier questions, so follow-up questions should include the necessary context. Citation ID validation checks that cited IDs came from retrieved passages; it does not independently prove that generated claims are factually supported. The source handbook is for Academic Year 2023/2024 and the 25th Batch. RuhEng AI is an independent student project, not an official university service; confirm important decisions with the relevant university office.

The UI tests use Streamlit AppTest and mocked backend responses, so ordinary tests do not download models or alter the production database. The full suite includes the prior backend tests and `tests/test_ui.py`; real cached-model and Ollama integration tests remain opt-in as documented above. No screenshot is checked in because the UI was not captured from a browser during implementation.

## Setup

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
