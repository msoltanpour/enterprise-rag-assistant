import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from core.config import get_settings


@dataclass
class ChunkMetadata:
    chunk_id: str
    source_type: str
    source_name: str
    page: Optional[int]
    url: Optional[str]
    text_preview: str
    created_at: datetime


class MetadataStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.metadata_db_path
        self._ensure_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        conn = self._get_conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    page INTEGER,
                    url TEXT,
                    text_preview TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS style_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_name TEXT NOT NULL,
                    text_preview TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def upsert_chunks(self, items: Iterable[ChunkMetadata]) -> None:
        conn = self._get_conn()
        try:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, source_type, source_name, page, url, text_preview, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item.chunk_id,
                        item.source_type,
                        item.source_name,
                        item.page,
                        item.url,
                        item.text_preview,
                        item.created_at.isoformat(),
                    )
                    for item in items
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def upsert_style_chunks(
        self, items: Iterable[Dict[str, Any]]
    ) -> None:
        conn = self._get_conn()
        try:
            conn.executemany(
                """
                INSERT OR REPLACE INTO style_chunks (
                    chunk_id, source_name, text_preview, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        item["chunk_id"],
                        item["source_name"],
                        item["text_preview"],
                        item["created_at"].isoformat(),
                    )
                    for item in items
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def list_sources(self) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            cur = conn.execute(
                """
                SELECT source_type, source_name,
                       MIN(created_at) AS first_ingested,
                       MAX(created_at) AS last_ingested,
                       COUNT(*) AS chunks
                FROM chunks
                GROUP BY source_type, source_name
                ORDER BY last_ingested DESC
                """
            )
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def get_metadata_batch(self, ids: List[str]) -> Dict[str, ChunkMetadata]:
        if not ids:
            return {}
        conn = self._get_conn()
        try:
            placeholders = ",".join("?" for _ in ids)
            cur = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", ids
            )
            result: Dict[str, ChunkMetadata] = {}
            for row in cur.fetchall():
                result[row["chunk_id"]] = ChunkMetadata(
                    chunk_id=row["chunk_id"],
                    source_type=row["source_type"],
                    source_name=row["source_name"],
                    page=row["page"],
                    url=row["url"],
                    text_preview=row["text_preview"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                )
            return result
        finally:
            conn.close()

