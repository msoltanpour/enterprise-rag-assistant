from __future__ import annotations

from datetime import datetime
from typing import Optional

from sentence_transformers import SentenceTransformer

from core.config import get_settings
from core.ingestion.pdf_loader import load_pdf_chunks
from core.ingestion.web_loader import load_style_chunks, load_url_chunks
from core.retrieval.vector_store import build_vector_store
from core.utils.logging import get_logger
from core.utils.metadata_store import ChunkMetadata, MetadataStore


logger = get_logger(__name__)


def get_embedding_model() -> SentenceTransformer:
    settings = get_settings()
    return SentenceTransformer(settings.embedding_model_name)


def ingest_sources(
    pdf_path: str,
    urls_path: str,
    style_path: Optional[str] = None,
) -> None:
    """
    Ingest PDF, URLs, and optional style file into FAISS + metadata store.
    """
    start_time = datetime.utcnow()
    logger.info(
        "starting_ingestion",
        extra={
            "extra": {
                "pdf_path": pdf_path,
                "urls_path": urls_path,
                "style_path": style_path,
            }
        },
    )

    settings = get_settings()
    embedding_model = get_embedding_model()
    knowledge_store = build_vector_store("knowledge", embedding_model)
    style_store = build_vector_store("style", embedding_model)
    metadata_store = MetadataStore(settings.metadata_db_path)

    # PDF
    pdf_chunks = load_pdf_chunks(pdf_path)
    if pdf_chunks:
        knowledge_store.add_texts(
            ids=[c.id for c in pdf_chunks],
            texts=[c.text for c in pdf_chunks],
        )
        metadata_store.upsert_chunks(
            [
                ChunkMetadata(
                    chunk_id=c.id,
                    source_type=c.source_type,
                    source_name=c.source_name,
                    page=c.page,
                    url=c.url,
                    text_preview=c.text[:400],
                    created_at=c.created_at,
                )
                for c in pdf_chunks
            ]
        )

    # URLs
    url_chunks = load_url_chunks(urls_path)
    if url_chunks:
        knowledge_store.add_texts(
            ids=[c.id for c in url_chunks],
            texts=[c.text for c in url_chunks],
        )
        metadata_store.upsert_chunks(
            [
                ChunkMetadata(
                    chunk_id=c.id,
                    source_type=c.source_type,
                    source_name=c.source_name,
                    page=c.page,
                    url=c.url,
                    text_preview=c.text[:400],
                    created_at=c.created_at,
                )
                for c in url_chunks
            ]
        )

    # Style
    if style_path:
        style_chunks = load_style_chunks(style_path)
        if style_chunks:
            style_store.add_texts(
                ids=[c.id for c in style_chunks],
                texts=[c.text for c in style_chunks],
            )
            metadata_store.upsert_style_chunks(
                [
                    {
                        "chunk_id": c.id,
                        "source_name": c.source_name,
                        "text_preview": c.text[:400],
                        "created_at": c.created_at,
                    }
                    for c in style_chunks
                ]
            )

    elapsed_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
    logger.info(
        "completed_ingestion",
        extra={"extra": {"elapsed_ms": elapsed_ms}},
    )

