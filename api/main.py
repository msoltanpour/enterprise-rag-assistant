from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from core.config import get_settings
from core.ingestion.ingest_pipeline import ingest_sources, get_embedding_model
from core.llm.client import LLMClient
from core.llm.prompt_builder import build_chat_prompt
from core.retrieval.retriever import KnowledgeRetriever
from core.utils.logging import get_logger
from core.utils.metadata_store import MetadataStore


logger = get_logger(__name__)

app = FastAPI(title="Enterprise RAG Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    # Lower default top_k for faster CPU inference
    top_k: int = Field(3, ge=1, le=10)
    source_filter: Optional[List[Literal["pdf", "url"]]] = None


class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    retrieved_context_ids: List[str]
    latency_ms: float
    debug: Dict[str, Any]


class IngestRequest(BaseModel):
    pdf_path: str
    urls_path: str
    style_path: Optional[str] = None


class SourceInfo(BaseModel):
    source_type: str
    source_name: str
    first_ingested: str
    last_ingested: str
    chunks: int


embedding_model: SentenceTransformer | None = None
retriever: KnowledgeRetriever | None = None
llm_client: LLMClient | None = None
metadata_store: MetadataStore | None = None


def init_components() -> None:
    global embedding_model, retriever, llm_client, metadata_store
    if embedding_model is None:
        embedding_model = get_embedding_model()
    if metadata_store is None:
        metadata_store = MetadataStore()
    if retriever is None:
        assert embedding_model is not None
        retriever = KnowledgeRetriever(embedding_model=embedding_model, metadata_store=metadata_store)
    if llm_client is None:
        llm_client = LLMClient()


@app.on_event("startup")
def on_startup() -> None:
    get_settings()
    init_components()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(request: IngestRequest) -> Dict[str, Any]:
    try:
        ingest_sources(
            pdf_path=request.pdf_path,
            urls_path=request.urls_path,
            style_path=request.style_path,
        )
        # Re-init retriever to see new indexes
        global embedding_model, retriever
        embedding_model = get_embedding_model()
        retriever = KnowledgeRetriever(embedding_model=embedding_model)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # pragma: no cover - generic safety
        logger.exception("ingestion_failed", extra={"extra": {"error": str(e)}})
        raise HTTPException(status_code=500, detail="Ingestion failed") from e
    return {"status": "ok"}


@app.get("/sources", response_model=List[SourceInfo])
def list_sources() -> List[SourceInfo]:
    init_components()
    assert metadata_store is not None
    raw = metadata_store.list_sources()
    return [SourceInfo(**item) for item in raw]


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    init_components()
    assert retriever is not None
    assert llm_client is not None

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message must not be empty")

    knowledge_chunks = retriever.retrieve_knowledge(
        query=request.message,
        top_k=request.top_k,
        source_filter=request.source_filter,
    )
    style_snippets = retriever.retrieve_style(request.message, top_k=3)

    from core.llm.prompt_builder import build_chat_prompt

    prompt = build_chat_prompt(
        question=request.message,
        knowledge_chunks=knowledge_chunks,
        style_snippets=style_snippets,
    )

    citations: List[Dict[str, Any]] = []
    retrieved_ids: List[str] = []
    for ch in knowledge_chunks:
        meta = ch.metadata
        entry: Dict[str, Any] = {
            "id": ch.id,
            "type": meta.source_type,
            "source_name": meta.source_name,
            "page": meta.page,
            "url": meta.url,
        }
        citations.append(entry)
        retrieved_ids.append(ch.id)

    llm_resp = llm_client.chat(
        prompt=prompt,
        citations=citations,
        retrieved_context_ids=retrieved_ids,
    )

    debug = {
        "retrieval_count": len(knowledge_chunks),
        "style_snippet_count": len(style_snippets),
        "token_usage": llm_resp.token_usage,
    }

    return ChatResponse(
        answer=llm_resp.answer,
        citations=llm_resp.citations,
        retrieved_context_ids=llm_resp.retrieved_context_ids,
        latency_ms=llm_resp.latency_ms,
        debug=debug,
    )


@app.get("/ui")
def ui() -> Any:
    # Simple inline HTML UI
    html = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <title>Enterprise RAG Assistant</title>
    <style>
      body { font-family: system-ui, sans-serif; margin: 2rem; max-width: 800px; }
      textarea { width: 100%; height: 120px; }
      pre { background: #f5f5f5; padding: 1rem; overflow-x: auto; }
      .answer { margin-top: 1rem; padding: 1rem; border-radius: 8px; background: #fafafa; border: 1px solid #eee; }
      button { padding: 0.5rem 1rem; margin-top: 0.5rem; }
    </style>
  </head>
  <body>
    <h2>Enterprise RAG Assistant</h2>
    <p>Ask a question based on the ingested PDF and URLs.</p>
    <textarea id="message" placeholder="Type your question..."></textarea><br/>
    <button onclick="send()">Send</button>
    <div id="result"></div>
    <script>
      async function send() {
        const message = document.getElementById('message').value;
        const resDiv = document.getElementById('result');
        resDiv.innerHTML = 'Loading...';
        try {
          const res = await fetch('/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({message})
          });
          const data = await res.json();
          resDiv.innerHTML = '<div class="answer"><strong>Answer:</strong><br/>' +
            data.answer.replace(/\\n/g, '<br/>') +
            '<br/><br/><strong>Citations:</strong><pre>' +
            JSON.stringify(data.citations, null, 2) +
            '</pre></div>';
        } catch (e) {
          resDiv.innerHTML = 'Error: ' + e;
        }
      }
    </script>
  </body>
</html>
    """
    from fastapi.responses import HTMLResponse

    return HTMLResponse(content=html)

