from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from core.config import get_settings


@dataclass
class TextChunk:
    id: str
    text: str
    source_type: str  # "pdf" | "url"
    source_name: str
    page: Optional[int]
    url: Optional[str]
    created_at: datetime


def simple_char_chunk(
    text: str,
    source_type: str,
    source_name: str,
    page: Optional[int] = None,
    url: Optional[str] = None,
) -> List[TextChunk]:
    """
    Approximate token-based chunks using character counts.
    """
    settings = get_settings()
    size = settings.chunk_size_chars
    overlap = settings.chunk_overlap_chars
    chunks: List[TextChunk] = []
    start = 0
    idx = 0
    now = datetime.utcnow()

    text = text.strip()
    if not text:
        return []

    while start < len(text):
        end = min(len(text), start + size)
        chunk_text = text[start:end]
        chunk_id = f"{source_type}:{source_name}:{page or 0}:{idx}"
        chunks.append(
            TextChunk(
                id=chunk_id,
                text=chunk_text,
                source_type=source_type,
                source_name=source_name,
                page=page,
                url=url,
                created_at=now,
            )
        )
        if end == len(text):
            break
        start = end - overlap
        idx += 1

    return chunks

