from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from sentence_transformers import SentenceTransformer

from core.retrieval.vector_store import VectorStore, build_vector_store
from core.utils.metadata_store import MetadataStore, ChunkMetadata


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: ChunkMetadata


class KnowledgeRetriever:
    def __init__(
        self,
        embedding_model: SentenceTransformer,
        metadata_store: Optional[MetadataStore] = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.metadata_store = metadata_store or MetadataStore()
        self.knowledge_store: VectorStore = build_vector_store(
            "knowledge", embedding_model=self.embedding_model
        )
        self.style_store: VectorStore = build_vector_store(
            "style", embedding_model=self.embedding_model
        )
        # Load text content for chunks lazily using metadata preview when needed.

    def retrieve_knowledge(
        self, query: str, top_k: int = 5, source_filter: Optional[List[str]] = None
    ) -> List[RetrievedChunk]:
        raw_results = self.knowledge_store.search(query, top_k=top_k)
        ids = [cid for cid, _ in raw_results]
        meta_map: Dict[str, ChunkMetadata] = self.metadata_store.get_metadata_batch(ids)
        filtered: List[RetrievedChunk] = []
        for cid, score in raw_results:
            meta = meta_map.get(cid)
            if not meta:
                continue
            if source_filter and meta.source_type not in source_filter:
                continue
            filtered.append(
                RetrievedChunk(
                    id=cid,
                    text=meta.text_preview,
                    score=score,
                    metadata=meta,
                )
            )
        return filtered

    def retrieve_style(self, query: str, top_k: int = 3) -> List[str]:
        raw_results = self.style_store.search(query, top_k=top_k)
        # For style, we only stored preview text equal to full style chunk
        # Use metadata_store.style_chunks via separate table is possible, but for demo,
        # we will only rely on ids and not strict provenance.
        # To keep things simple, style index will not rely on metadata lookups.
        # The ids file is not enough to get text back, but since style is tone only,
        # we will instead cache style texts into preview when ingesting and reuse that.
        # This is already done in MetadataStore.upsert_style_chunks.
        # For retrieval, we can simply query that table by ids.
        # To keep API simple here, we re-use MetadataStore with a helper.
        from sqlite3 import Row
        from core.config import get_settings
        import sqlite3

        settings = get_settings()
        conn = sqlite3.connect(settings.metadata_db_path)
        conn.row_factory = Row
        try:
            ids = [cid for cid, _ in raw_results]
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            cur = conn.execute(
                f"SELECT chunk_id, text_preview FROM style_chunks WHERE chunk_id IN ({placeholders})",
                ids,
            )
            text_by_id = {row["chunk_id"]: row["text_preview"] for row in cur.fetchall()}
        finally:
            conn.close()
        ordered: List[str] = []
        for cid, _ in raw_results:
            txt = text_by_id.get(cid)
            if txt:
                ordered.append(txt)
        return ordered

