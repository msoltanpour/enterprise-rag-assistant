from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

import requests
import trafilatura
from bs4 import BeautifulSoup

from core.ingestion.chunking import TextChunk, simple_char_chunk


def _extract_with_trafilatura(url: str, html: str) -> str:
    downloaded = trafilatura.extract(html, url=url, include_comments=False)
    return downloaded or ""


def _extract_with_bs4(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for script in soup(["script", "style", "noscript"]):
        script.decompose()
    text = soup.get_text(separator="\n")
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def load_url_chunks(urls_path: str) -> List[TextChunk]:
    path = Path(urls_path)
    if not path.exists():
        raise FileNotFoundError(f"URLs file not found at {urls_path}")

    chunks: List[TextChunk] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        url = line.strip()
        if not url or url.startswith("#"):
            continue
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
        except Exception:
            # Skip URLs that are not accessible (e.g., 403/404)
            continue
        html = resp.text

        text = _extract_with_trafilatura(url, html)
        if not text:
            text = _extract_with_bs4(html)
        if not text:
            continue

        url_chunks = simple_char_chunk(
            text=text,
            source_type="url",
            source_name=url,
            page=None,
            url=url,
        )
        chunks.extend(url_chunks)
    return chunks


def load_style_chunks(style_path: str) -> List[TextChunk]:
    """
    Load admin style examples as generic text chunks. These are NEVER used as factual sources.
    """
    path = Path(style_path)
    if not path.exists():
        raise FileNotFoundError(f"Style file not found at {style_path}")

    text = path.read_text(encoding="utf-8")
    now = datetime.utcnow()
    base_chunks = simple_char_chunk(
        text=text,
        source_type="style",
        source_name=path.name,
        page=None,
        url=None,
    )
    # Ensure IDs are unique and clearly marked as style
    chunks: List[TextChunk] = []
    for idx, c in enumerate(base_chunks):
        chunks.append(
            TextChunk(
                id=f"style:{path.name}:{idx}",
                text=c.text,
                source_type="style",
                source_name=path.name,
                page=None,
                url=None,
                created_at=now,
            )
        )
    return chunks

