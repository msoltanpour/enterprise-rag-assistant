## Enterprise RAG Assistant – Technical Overview

This document explains the architecture, components, and design decisions of the **enterprise-rag-assistant** repo so another engineer can understand and extend it safely.

---

### 1. High-level architecture

- **Goal**: A RAG chatbot that:
  - Answers **only** from:
    - One admin-provided **PDF**
    - A curated list of **URLs**
  - Optionally conditions on **admin style examples** (tone only, no facts).
  - Always returns **citations** (PDF page or URL) and a strict fallback:
    - `I don't know based on the provided sources.`

- **Key technologies**
  - Backend: `FastAPI`, served with `uvicorn`
  - LLM: HuggingFace Transformers, open-source instruct model (default CPU-friendly `Qwen/Qwen2.5-1.5B-Instruct`)
  - Embeddings: `sentence-transformers` (default `BAAI/bge-small-en-v1.5`)
  - Vector store: `faiss-cpu` (local, on-disk)
  - Parsing:
    - PDF: `PyMuPDF` (`fitz`)
    - Web: `trafilatura`, fallback `beautifulsoup4`
  - Config: `pydantic-settings` + `.env`
  - Logging: `loguru` (JSON-structured)
  - Metadata: `sqlite3` (chunk metadata and style chunks)

- **No training**
  - All models are **pretrained**; the project performs **only inference**.
  - “Ingestion” = parse documents → chunk text → embed text → populate FAISS + SQLite.

---

### 2. Directory structure (code-focused)

- `api/`
  - `main.py`: FastAPI app, endpoints, global component initialization.

- `core/`
  - `config.py`: Pydantic `Settings` and lazy `get_settings`.
  - `ingestion/`
    - `chunking.py`: character-based chunking into `TextChunk` objects.
    - `pdf_loader.py`: extract text per page with PyMuPDF, then chunk.
    - `web_loader.py`: fetch URLs, extract main text (trafilatura → BeautifulSoup), chunk; also load style text.
    - `ingest_pipeline.py`: orchestrates ingestion: parse → chunk → embed → index → metadata.
  - `retrieval/`
    - `vector_store.py`: lightweight FAISS wrapper (`VectorStore`) with disk persistence.
    - `retriever.py`: combines FAISS results with metadata → `RetrievedChunk`; separate knowledge/style retrieval.
  - `llm/`
    - `prompt_builder.py`: builds RAG prompt with clear separation of FACTS vs STYLE contexts.
    - `client.py`: HuggingFace-based `LLMClient` that runs inference on the selected model.
  - `utils/`
    - `logging.py`: loguru-based JSON logging setup.
    - `metadata_store.py`: handles SQLite schema and CRUD for knowledge + style chunk metadata.

- `scripts/`
  - `ingest_cli.py`: CLI front-end to `ingest_sources` for local use.

- `eval/`
  - `evaluate.py`: simple evaluation script.
  - `sample_eval.jsonl`: example questions with expected source type.

- `tests/`
  - `test_chunking.py`: ensures chunker returns sane chunks and metadata.
  - `test_metadata_store.py`: verifies SQLite metadata round-trip.
  - `test_retrieval_shapes.py`: smoke-test for FAISS search shapes.

---

### 3. Configuration and environment

**File**: `core/config.py`  
**Env template**: `.env.example`

- `Settings` fields (key ones):
  - `hf_model_name` (`HF_MODEL_NAME`): HuggingFace LLM id (default `Qwen/Qwen2.5-1.5B-Instruct`).
  - `hf_max_new_tokens` (`HF_MAX_NEW_TOKENS`): max generation length.
  - `hf_device` (`HF_DEVICE`): `"cpu"` or `"cuda"` (auto-placed if not CPU).
  - `embedding_model_name` (`EMBEDDING_MODEL_NAME`): sentence-transformers embedding model (default `BAAI/bge-small-en-v1.5`).
  - `index_dir` (`INDEX_DIR`): base path for FAISS indexes.
  - `metadata_db_path` (`METADATA_DB_PATH`): SQLite file path.
  - `log_level` (`LOG_LEVEL`): logging threshold.
  - `chunk_size_chars`, `chunk_overlap_chars`: approximate tokenized chunk size/overlap via characters.

- `get_settings()`:
  - Loads `.env` automatically.
  - Ensures `index_dir` and `metadata_db_path` directory exist.
  - Returns a singleton `Settings` instance used across the app.

**Design note**: Centralizing config ensures consistent paths and model names across ingestion, retrieval, and API layers.

---

### 4. Ingestion pipeline

**Entry points**:
- CLI: `python -m scripts.ingest_cli --pdf ... --urls ... --style ...`
- API: `POST /ingest`

**Core function**: `core.ingestion.ingest_pipeline.ingest_sources(pdf_path, urls_path, style_path=None)`

Flow:
1. **Logging**:
   - Logs `starting_ingestion` with paths and then `completed_ingestion` with `elapsed_ms`.
2. **Model setup**:
   - `get_embedding_model()` loads the embedding model (`SentenceTransformer`).
   - `build_vector_store("knowledge")` and `build_vector_store("style")` instantiate FAISS stores.
   - `MetadataStore` connects to SQLite and ensures schema.
3. **PDF ingestion** (`load_pdf_chunks`):
   - Opens PDF via PyMuPDF.
   - For each page:
     - Extracts text using `page.get_text()`.
     - Passes text to `simple_char_chunk` with `source_type="pdf"`, `source_name` = filename, `page` = page index + 1.
   - Adds all PDF chunks to:
     - Knowledge FAISS store (IDs + text).
     - Metadata store, with:
       - `chunk_id`, `source_type="pdf"`, `source_name`, `page`, `url=None`, `text_preview`, `created_at`.
4. **URL ingestion** (`load_url_chunks`):
   - Reads URLs from `urls.txt`, skipping empty or commented lines (`#`).
   - For each URL:
     - `requests.get(url, timeout=15)`; if any error or non-2xx, URL is **skipped** (no crash).
     - Extracts text via:
       - `trafilatura.extract` (preferred).
       - If empty, fallback to BeautifulSoup plaintext extraction.
     - Chunks with `simple_char_chunk`, `source_type="url"`, `source_name` = URL, `url` = URL.
   - Adds URL chunks to:
     - Knowledge FAISS store.
     - Metadata store (`source_type="url"`, `page=None`).
5. **Style ingestion** (`load_style_chunks`):
   - Optional `admin_style.txt` (tone examples only).
   - Reads entire file as text, chunks it with `simple_char_chunk` but marks as `source_type="style"`.
   - IDs are forced into format `style:<filename>:<idx>` to separate them.
   - Embeds into a **separate** FAISS index (`"style"`).
   - Upserts into `style_chunks` table in SQLite (text is stored as `text_preview`).

**Chunking details** (`simple_char_chunk`):
- Approximates tokens using characters:
  - `size = chunk_size_chars` (default 2200)
  - `overlap = chunk_overlap_chars` (default 300)
- Creates overlapping slices: `[0:size]`, `[size-overlap:2*size-overlap]`, etc.
- Produces `TextChunk` with:
  - `id = f"{source_type}:{source_name}:{page or 0}:{idx}"`
  - `text`
  - `source_type`, `source_name`
  - `page`, `url`
  - `created_at` (UTC timestamp)

**Metadata schema** (`MetadataStore`):
- `chunks` table:
  - `chunk_id TEXT PRIMARY KEY`
  - `source_type TEXT`
  - `source_name TEXT`
  - `page INTEGER`
  - `url TEXT`
  - `text_preview TEXT`
  - `created_at TEXT`
- `style_chunks` table:
  - `chunk_id TEXT PRIMARY KEY`
  - `source_name TEXT`
  - `text_preview TEXT`
  - `created_at TEXT`

---

### 5. Retrieval & vector store

**VectorStore** (`core/retrieval/vector_store.py`):
- Maintains a FAISS `IndexFlatIP` and parallel `ids` list.
- Uses the shared embedding model to:
  - Encode texts into float32 numpy arrays.
  - Normalize vectors (`faiss.normalize_L2`) so inner product = cosine similarity.
- Persists:
  - `index.faiss` (FAISS index).
  - `ids.txt` (one chunk id per line).

**KnowledgeRetriever** (`core/retrieval/retriever.py`):
- Constructed with:
  - `embedding_model: SentenceTransformer`
  - `metadata_store: MetadataStore`
  - Internal `VectorStore`s:
    - `knowledge_store` (index `"knowledge"`)
    - `style_store` (index `"style"`)

- `retrieve_knowledge(query, top_k, source_filter=None)`:
  - Calls `knowledge_store.search(query, top_k)` → list of `(chunk_id, score)`.
  - Fetches metadata for IDs via `MetadataStore.get_metadata_batch`.
  - Optionally filters by `source_filter` (`["pdf"]`, `["url"]`, etc.).
  - Returns list of `RetrievedChunk`:
    - `id`
    - `text` = `text_preview` from metadata
    - `score`
    - `metadata: ChunkMetadata`

- `retrieve_style(query, top_k)`:
  - Uses `style_store.search` to get `(chunk_id, score)` from the style FAISS index.
  - Looks up text in `style_chunks` table by IDs.
  - Returns **only the style texts** (no metadata), as an ordered list of snippets for tone conditioning.

**Design note**: Knowledge and style live in **completely separate indexes and tables** to avoid ever confusing style examples with factual sources.

---

### 6. Prompting & generation

**Prompt building** (`core/llm/prompt_builder.py`):

- Input:
  - `question: str`
  - `knowledge_chunks: List[RetrievedChunk]`
  - `style_snippets: List[str]`

- Behavior:
  - Builds a **FACTS CONTEXT** block:
    - For each retrieved chunk, labels and includes text:
      - PDFs: `[i] PDF <pdf_name> p.<page>`
      - URLs: `[i] URL <url>`
    - These are concatenated with their text content.
  - Builds a **STYLE CONTEXT** block:
    - Joins style snippets; if none, inserts `[no style context]`.
  - Constructs a **system prompt** that explicitly instructs:
    - Use **only** FACTS CONTEXT for answers.
    - Style context is **tone only**, never facts.
    - Always produce citations:
      - PDFs: `(PDF: <pdf_name>, page <page_number>)`
      - URLs: `(URL: <url>)`
    - If unsupported: respond exactly with
      - `I don't know based on the provided sources.`
  - Returns `BuiltPrompt`:
    - `system_prompt: str`
    - `messages: List[{"role": "user", "content": <combined user content>}]`

**LLM client** (`core/llm/client.py`):

- Loads model + tokenizer via:
  - `AutoTokenizer.from_pretrained(hf_model_name)`
  - `AutoModelForCausalLM.from_pretrained(hf_model_name, ...)`
- Device handling:
  - If `HF_DEVICE="cpu"`: stays on CPU.
  - Otherwise: uses `device_map="auto"` (e.g., CUDA) with `torch.float16`.

- `chat(prompt, citations, retrieved_context_ids)`:
  - Concatenates:
    - `<system_prompt>\n\n<user_message>`
  - Tokenizes and runs:

    ```python
    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        generation_config=generation_config,
    )
    ```

  - Slices off the prompt portion from `output_ids` to get only the answer.
  - Decodes with `skip_special_tokens=True`.
  - Computes approximate token usage:
    - `input_tokens`, `output_tokens`, `total_tokens`.
  - Logs a JSON event `llm_call_completed` with:
    - `latency_ms`, `token_usage`, `retrieved_ids`.
  - Returns `LLMResponse`:
    - `answer`
    - `citations` (passed through from caller)
    - `retrieved_context_ids`
    - `latency_ms`
    - `token_usage`

**Important**: The LLM is instructed, not hard-constrained, to follow grounding rules; evaluation and demo expectations assume it behaves reasonably with these prompts.

---

### 7. FastAPI API layer

**File**: `api/main.py`

Global components:
- `embedding_model: SentenceTransformer | None`
- `retriever: KnowledgeRetriever | None`
- `llm_client: LLMClient | None`
- `metadata_store: MetadataStore | None`

`init_components()` lazily creates them on first use or at startup:
- `get_embedding_model()` (same as ingestion).
- `MetadataStore()`
- `KnowledgeRetriever(embedding_model, metadata_store)`
- `LLMClient()`

**Startup hook**:
- `@app.on_event("startup")`:
  - Calls `get_settings()` and `init_components()`.

**CORS**:
- Configured to allow all origins, methods, and headers for demo simplicity.

Endpoints:

- `GET /health`
  - Returns `{"status": "ok"}`.

- `POST /ingest`
  - Body: `IngestRequest { pdf_path, urls_path, style_path? }`.
  - Calls `ingest_sources`.
  - On success, reinitializes `embedding_model` and `retriever` to see new indexes.
  - Errors:
    - `FileNotFoundError` → HTTP 400.
    - Other exceptions → HTTP 500 with generic message (logged in detail).

- `GET /sources`
  - Returns a list of `SourceInfo` from `MetadataStore.list_sources()`:
    - `source_type`, `source_name`, `first_ingested`, `last_ingested`, `chunks`.

- `POST /chat`
  - Body: `ChatRequest`:
    - `message: str`
    - `session_id?: str` (not used in logic, but reserved for future conversation state)
    - `top_k?: int` (1–20)
    - `source_filter?: ["pdf","url"]`
  - Flow:
    1. Validate non-empty message.
    2. `retriever.retrieve_knowledge(message, top_k, source_filter)`.
    3. `retriever.retrieve_style(message, top_k=3)`.
    4. Build prompt via `build_chat_prompt`.
    5. Construct `citations` array from retrieved chunks:
       - `{ id, type: source_type, source_name, page, url }`.
    6. Call `llm_client.chat`.
    7. Return `ChatResponse`:
       - `answer`
       - `citations`
       - `retrieved_context_ids`
       - `latency_ms`
       - `debug`:
         - `retrieval_count`
         - `style_snippet_count`
         - `token_usage`

- `GET /ui`
  - Returns a small static HTML page with:
    - `textarea` for user message.
    - Button that `fetch`es `/chat` and renders answer + citations.

---

### 8. Logging and observability

**Implementation**: `core/utils/logging.py` using `loguru`.

- `setup_logging()`:
  - Removes default loguru sinks.
  - Adds a single sink with `serialize=True` so each log line is a JSON object.
  - Level from `LOG_LEVEL`.

- `get_logger(name)`:
  - Ensures logging is configured.
  - Returns a logger bound with `{"logger": name}`.

Usage examples:
- In ingestion:
  - Logs `starting_ingestion` and `completed_ingestion` with fields:
    - `pdf_path`, `urls_path`, `style_path`, `elapsed_ms`.
- In LLM client:
  - Logs `llm_call_completed`:
    - `latency_ms`, `token_usage`, `retrieved_ids`.

For demos, you can tail stdout to show:
- Structured logs during ingestion.
- LLM latency and token statistics during chat calls.

---

### 9. Evaluation

**Script**: `eval/evaluate.py`

- Reads JSONL with entries:

  ```json
  {"question": "What is the main purpose of the sample PDF?", "expected_source_type": "pdf"}
  ```

- For each question:
  - Calls `/chat` with `{"message": question, "top_k": 5}`.
  - Measures end-to-end latency.
  - Inspects `citations` and `retrieved_context_ids`.
  - Computes:
    - **Groundedness proxy**: answer has at least one citation with `type == expected_source_type`.
    - **Retrieval hit-rate proxy**: approximated by presence of the expected type in citations.
  - Prints per-question metrics and an overall summary:
    - `Questions`, `Groundedness proxy`, `Average latency_ms`.

This is intentionally simple but shows how you can evaluate:
- Whether the system is citing the expected source types.
- Basic latency characteristics.

---

### 10. Tests and extensibility

**Tests**:
- `test_chunking.py`:
  - Ensures `simple_char_chunk` returns non-empty chunks with proper metadata.
- `test_metadata_store.py`:
  - Ensures metadata can be written and read back from SQLite accurately.
- `test_retrieval_shapes.py`:
  - Builds a small test FAISS index with `BAAI/bge-small-en-v1.5`.
  - Confirms `search` returns list of `(id, score)` tuples.

**Extending the system**:

- **Swap LLM model**:
  - Edit `.env` → `HF_MODEL_NAME` to any compatible open-source instruct model (e.g., Llama 3, Qwen).
  - No code changes needed if it’s a decoder-only causal LM.

- **Swap embedding model**:
  - Edit `.env` → `EMBEDDING_MODEL_NAME` (`BAAI/bge-*`, `intfloat/e5-*`, etc.).
  - Re-run ingestion to rebuild indexes.

- **Add cross-encoder reranking**:
  - Add a `sentence-transformers` cross-encoder in `retriever.py`.
  - After FAISS search, re-score top N by cross-encoder, sort, and truncate.

- **Add authentication / multi-tenant support**:
  - Introduce auth middleware in `api.main`.
  - Scope `index_dir` and `metadata_db_path` per-tenant if needed.

- **Add more document types**:
  - Implement additional loaders in `core/ingestion/` (e.g., `markdown_loader.py`) that output `TextChunk`s.
  - Wire them into `ingest_sources` with new `source_type`s.

This overview should be enough for another engineer to:
- Understand the data flow from ingestion → retrieval → LLM.
- Modify models or chunking behavior.
- Extend endpoints or logging.
- Safely adapt the system to new domains or deployment environments.

