## Enterprise RAG Assistant

Production-ready demo of an enterprise-style RAG chatbot that answers questions **only** from:
- An admin-provided PDF
- A curated list of admin-provided URLs

Built with **FastAPI**, **FAISS**, and **sentence-transformers**, with optional style conditioning for an "owner tone" that never contributes facts.

All models are **pretrained open-source models only**:
- **LLM** (HuggingFace Transformers, inference only; no training in this repo)
  - Default (CPU-friendly): `Qwen/Qwen2.5-1.5B-Instruct` (configurable via `HF_MODEL_NAME`)
  - Heavier alternatives (need strong GPU): `mistralai/Mistral-7B-Instruct-v0.2`, `meta-llama/Meta-Llama-3-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`
- **Embeddings** (sentence-transformers, inference only)
  - Default: `BAAI/bge-small-en-v1.5` (configurable via `EMBEDDING_MODEL_NAME`)
  - Alternative: `intfloat/e5-base-v2`

There is **no model training loop** in this project; ingestion only builds FAISS indexes over embeddings.

### Repository layout

- `api/`: FastAPI application (`main.py`)
- `core/`: Core logic
  - `ingestion/`: PDF/URL loaders, chunking, ingestion pipeline
  - `retrieval/`: FAISS vector store + retriever
  - `llm/`: Prompt building and LLM client
  - `utils/`: Logging and metadata store
- `data/`: Local indexes and metadata (ignored by git)
- `eval/`: Evaluation scripts and sample JSONL
- `tests/`: Basic unit tests
- `samples/`: Example `urls.txt` and `admin_style.txt`
- `scripts/`: CLI helper to run ingestion locally
- `TECHNICAL_OVERVIEW.md`: in-depth architecture & developer guide

### 1. Setup (local)

- **Python**: 3.11

```bash
cd enterprise-rag-assistant
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env to choose HF_MODEL_NAME / EMBEDDING_MODEL_NAME / HF_DEVICE
```

### 2. Ingest sources

Inputs:
- `PDF` file path
- `urls.txt` (one URL per line)
- Optional `admin_style.txt` (owner tone examples; used only for style)

Example (using the provided samples directory as a template for URLs and style):

```bash
python -m scripts.ingest_cli --pdf /absolute/path/to/your.pdf --urls samples/urls.txt --style samples/admin_style.txt
```

This builds:
- A FAISS **knowledge index** (PDF + URLs)
- A FAISS **style index** (if style file provided)
- A **SQLite metadata store** mapping `chunk_id -> {source_type, source_name, page, url, text_preview}`.

### 3. Run the API (local)

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

List ingested sources:

```bash
curl http://localhost:8000/sources
```

Trigger ingestion via API:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "pdf_path": "/absolute/path/to/your.pdf",
    "urls_path": "samples/urls.txt",
    "style_path": "samples/admin_style.txt"
  }'
```

Chat:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Summarize the main purpose of the PDF.",
    "top_k": 5,
    "source_filter": ["pdf","url"]
  }'
```

Response format:
- **answer**: Generated text
- **citations**: `[{type: "pdf"|"url", source_name, page, url}]`
- **retrieved_context_ids**: Chunk ids used for retrieval
- **latency_ms**: End‑to‑end model latency
- **debug**: Retrieval counts and token usage (if provided by LLM)

### 4. Minimal UI

A tiny static HTML UI is served at:

```bash
http://localhost:8000/ui
```

It sends questions to `/chat` and shows answers + raw citations.

### 5. Docker & docker-compose

Build and run with Docker:

```bash
docker build -t enterprise-rag-assistant .
docker run --rm -p 8000:8000 --env-file .env \
  -v "$(pwd)/data:/app/data" \
  enterprise-rag-assistant
```

Or with `docker-compose`:

```bash
docker-compose up --build
```

Then:
- Hit `http://localhost:8000/health` to verify
- Run ingestion inside the container or mount your PDF + `urls.txt` and call `/ingest`

### 6. RAG + citations behavior

- Ingestion splits PDF and web content into overlapping text chunks (~500–800 token equivalent via characters).
- Each chunk is embedded with `sentence-transformers` (default: `BAAI/bge-small-en-v1.5`) into a local FAISS index.
- At query time:
  - The query is embedded and **top_k** chunks are retrieved.
  - Optional reranking is done via cosine similarity (FAISS inner product with normalized vectors).
  - **Style snippets** are retrieved from a separate style index (if configured).
  - The LLM prompt clearly separates:
    - **FACTS CONTEXT**: PDF + URL chunks (only allowed source of facts)
    - **STYLE CONTEXT**: tone only, never used for facts
  - The system prompt enforces:
    - Answers must be grounded in FACTS CONTEXT.
    - Every answer must include citations:
      - PDF: `(PDF: <pdf_name>, page <page_number>)`
      - URL: `(URL: <url>)`
    - If unsupported: respond exactly with  
      `"I don't know based on the provided sources."`

### 7. Evaluation

The `eval/` directory contains:
- `sample_eval.jsonl`: Example questions with expected source types.
- `evaluate.py`: Script that sends queries to `/chat` and reports:
  - **Groundedness proxy**: Did the answer cite at least one source of the expected type?
  - **Retrieval hit-rate proxy**: Approximated via presence of correct source types in citations.
  - **Latency stats**: Per question and overall average.

Run evaluation:

```bash
python -m eval.evaluate \
  --eval-file eval/sample_eval.jsonl \
  --api-url http://localhost:8000/chat
```

### 8. Running tests

```bash
pytest -q
```

This covers:
- Chunking behavior
- Metadata store round‑trip
- Vector store retrieval shape

### 9. Demo checklist (what to show)

- **Setup & ingestion**
  - Show `.env` with `HF_MODEL_NAME`, `EMBEDDING_MODEL_NAME`, `HF_DEVICE=cpu`.
  - Run: `python -m scripts.ingest_cli --pdf data/private_jet_fundamentals.pdf --urls samples/urls.txt --style samples/admin_style.txt`.
  - Explain that this only computes embeddings + builds FAISS / metadata; **no training** happens.

- **API & UI**
  - Start API: `uvicorn api.main:app --host 0.0.0.0 --port 8000`.
  - Hit `GET /health` and `GET /sources` (show `private_jet_fundamentals.pdf`).
  - Open `http://localhost:8000/ui`, ask:
    - “Give me a high-level overview of private jet fundamentals.”
    - “What does the document say about operating costs?” (or any topic you know is covered).
  - Point out:
    - Answers quote or paraphrase from the **FACTS CONTEXT**.
    - Every answer ends with citations like `(PDF: private_jet_fundamentals.pdf, page X)` and `(URL: <url>)`.
    - If you ask something outside the sources (e.g., “Who is the CEO of Tesla?”), it should answer:
      - `I don't know based on the provided sources.`

- **Style conditioning**
  - Show `samples/admin_style.txt`.
  - Explain that these snippets are indexed in a **separate style FAISS index** and fed into the prompt as **STYLE CONTEXT (tone only)**.
  - Emphasize: style examples **never contribute facts**; they only change phrasing/voice.

- **Observability**
  - Tail the logs (e.g., `uvicorn` output) and show JSON log lines from **loguru**:
    - Ingestion logs with `pdf_path`, `urls_path`, `style_path`, `elapsed_ms`.
    - LLM logs with `latency_ms`, `token_usage`, and `retrieved_ids`.

- **Evaluation**
  - Run: `python -m eval.evaluate --eval-file eval/sample_eval.jsonl --api-url http://localhost:8000/chat`.
  - Show:
    - Groundedness proxy score.
    - Average latency.
  - Explain that you can extend `eval/sample_eval.jsonl` with your own questions + expected source types.



