from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from core.ingestion.chunking import TextChunk, simple_char_chunk


def load_pdf_chunks(pdf_path: str) -> List[TextChunk]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    doc = fitz.open(pdf_path)
    chunks: List[TextChunk] = []
    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        text = page.get_text()
        page_chunks = simple_char_chunk(
            text=text,
            source_type="pdf",
            source_name=path.name,
            page=page_index + 1,
            url=None,
        )
        chunks.extend(page_chunks)
    doc.close()
    return chunks

