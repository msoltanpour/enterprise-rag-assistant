from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from core.config import get_settings


class VectorStore:
    """
    Simple FAISS-based vector store persisted to disk.
    """

    def __init__(
        self,
        index_path: Path,
        ids_path: Path,
        embedding_model: SentenceTransformer,
    ) -> None:
        self.index_path = index_path
        self.ids_path = ids_path
        self.embedding_model = embedding_model
        self.index: faiss.IndexFlatIP | None = None
        self.ids: List[str] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.ids_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            raw_ids = self.ids_path.read_text(encoding="utf-8").splitlines()
            self.ids = [line.strip() for line in raw_ids if line.strip()]
        else:
            # Lazy init: create only when adding first vectors
            self.index = None
            self.ids = []

    def _ensure_index(self, dim: int) -> None:
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)

    def _persist(self) -> None:
        if self.index is None:
            return
        faiss.write_index(self.index, str(self.index_path))
        self.ids_path.write_text("\n".join(self.ids), encoding="utf-8")

    def add_texts(self, ids: List[str], texts: List[str]) -> None:
        if len(ids) != len(texts):
            raise ValueError("ids and texts must have same length")
        if not texts:
            return
        embeddings = self._embed(texts)
        dim = embeddings.shape[1]
        self._ensure_index(dim)
        assert self.index is not None
        self.index.add(embeddings)
        self.ids.extend(ids)
        self._persist()

    def _embed(self, texts: List[str]) -> np.ndarray:
        settings = get_settings()
        # For BGE family, we should normalize embeddings for cosine via inner product
        emb = self.embedding_model.encode(
            texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True
        ).astype("float32")
        # Normalize for cosine similarity
        faiss.normalize_L2(emb)
        return emb

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        if self.index is None or not self.ids:
            return []
        q_emb = self._embed([query])
        assert self.index is not None
        scores, idxs = self.index.search(q_emb, top_k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.ids):
                continue
            results.append((self.ids[idx], float(score)))
        return results


def build_vector_store(
    index_name: str, embedding_model: SentenceTransformer
) -> VectorStore:
    settings = get_settings()
    index_dir = settings.index_dir / index_name
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "index.faiss"
    ids_path = index_dir / "ids.txt"
    return VectorStore(index_path=index_path, ids_path=ids_path, embedding_model=embedding_model)

