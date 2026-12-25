"""
=============================================================
VidyaMantra — rag/vector_store.py
=============================================================
FAISS-based vector database for semantic search with support
for document isolation, source filtering, and rich metadata.
=============================================================
"""

from __future__ import annotations
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np
from utils.helpers import logger, FAISS_DIR, ensure_dir


@dataclass
class SearchResult:
    """Represents a single retrieved chunk with similarity score and metadata."""
    text: str
    score: float
    index: int
    source: str
    metadata: dict = field(default_factory=dict)
    page_or_slide: str = ""

    def __post_init__(self):
        if not self.page_or_slide and self.metadata:
            self.page_or_slide = self.metadata.get("page_or_slide", "")

    # Enable tuple unpacking for backwards compatibility if needed
    def __iter__(self):
        yield self.text
        yield self.score
        yield self.index
        yield self.source


class FAISSVectorStore:
    """FAISS Flat Inner Product store normalized for Cosine Similarity."""

    def __init__(self, dimension: int = 384):
        import faiss
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.texts: list[str] = []
        self.sources: list[str] = []
        self.metadata: list[dict] = []
        logger.info(f"FAISS store initialized (dim={dimension})")

    @property
    def size(self) -> int:
        return self.index.ntotal

    def add(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        source: str = "unknown",
        metadata: list[dict] | None = None,
    ):
        """Add text chunks and their embeddings into FAISS."""
        if len(texts) != embeddings.shape[0]:
            raise ValueError(f"Mismatch: {len(texts)} texts but {embeddings.shape[0]} embeddings")
        embeddings = embeddings.astype(np.float32)
        self.index.add(embeddings)
        self.texts.extend(texts)
        self.sources.extend([source] * len(texts))
        meta_list = metadata if metadata is not None else [{} for _ in range(len(texts))]
        self.metadata.extend(meta_list)
        logger.info(f"Added {len(texts)} chunks from '{source}' — total: {self.size}")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0,
        filter_source: str | None = None,
        filter_doc_id: str | None = None,
        query_text: str = "",
    ) -> list[SearchResult]:
        """
        Search for most similar vectors with hybrid lexical-semantic relevance.
        Optionally filter by source filename or doc_id for strict isolation.
        """
        if self.size == 0:
            return []

        # If filtering is requested, search across all or a wide candidate pool
        candidate_k = min(self.size, max(top_k * 20, 100) if (filter_source or filter_doc_id) else top_k)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)

        scores, indices = self.index.search(query_embedding, candidate_k)
        candidates: list[SearchResult] = []

        # Prepare stopwords for lexical overlap
        stop_words = {
            "the", "and", "for", "with", "that", "this", "from", "are", "what", "which",
            "how", "does", "explain", "about", "describe", "tell", "summarize", "find",
            "give", "show", "please", "into", "their", "there", "were", "been"
        }
        q_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", query_text.lower()) if t not in stop_words] if query_text else []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.texts):
                continue

            src = self.sources[idx]
            meta = self.metadata[idx] if idx < len(self.metadata) else {}

            # Strict Isolation: filter by source or doc_id if specified
            if filter_source and src != filter_source:
                continue
            if filter_doc_id and meta.get("doc_id") != filter_doc_id:
                continue

            sem_score = float(score)
            chunk_text = self.texts[idx]
            final_score = sem_score

            # Hybrid lexical boost if query text is available
            if q_tokens:
                chunk_lower = chunk_text.lower()
                matches = sum(1 for t in q_tokens if t in chunk_lower)
                # Check for direct phrase match
                if len(q_tokens) >= 2:
                    joined = " ".join(q_tokens[:3])
                    if joined in chunk_lower:
                        matches += 1
                lex_score = min(matches / len(q_tokens), 1.0)
                # 70% semantic embedding + 30% lexical keyword overlap
                final_score = (0.70 * sem_score) + (0.30 * lex_score)

            if final_score < score_threshold:
                continue

            res = SearchResult(
                text=chunk_text,
                score=final_score,
                index=int(idx),
                source=src,
                metadata=meta,
                page_or_slide=meta.get("page_or_slide", ""),
            )
            candidates.append(res)

        # Sort candidate results by hybrid score descending
        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]

    def save(self, directory: str | Path = FAISS_DIR):
        """Persist index and metadata to disk."""
        import faiss
        save_dir = ensure_dir(directory)
        faiss.write_index(self.index, str(save_dir / "index.faiss"))
        with open(save_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dimension": self.dimension,
                    "texts": self.texts,
                    "sources": self.sources,
                    "metadata": self.metadata,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info(f"Saved FAISS index to {save_dir} ({self.size} vectors)")

    @classmethod
    def load(cls, directory: str | Path = FAISS_DIR) -> "FAISSVectorStore":
        """Load persisted index and metadata from disk."""
        import faiss
        load_dir = Path(directory)
        if not (load_dir / "index.faiss").exists():
            raise FileNotFoundError(f"No index at {load_dir}")
        index = faiss.read_index(str(load_dir / "index.faiss"))
        with open(load_dir / "metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        store = cls(dimension=meta["dimension"])
        store.index = index
        store.texts = meta["texts"]
        store.sources = meta["sources"]
        store.metadata = meta.get("metadata", [{}] * len(meta["texts"]))
        logger.info(f"Loaded FAISS index from {load_dir} ({store.size} vectors)")
        return store

    def remove_source(self, source: str) -> int:
        """Remove all vectors and chunks belonging to a specific source file."""
        if source not in self.sources:
            return 0
        keep_indices = [i for i, s in enumerate(self.sources) if s != source]
        removed_count = len(self.sources) - len(keep_indices)
        if not keep_indices:
            self.clear()
            return removed_count

        remaining_embeddings = np.array([self.index.reconstruct(i) for i in keep_indices], dtype=np.float32)
        self.texts = [self.texts[i] for i in keep_indices]
        self.sources = [self.sources[i] for i in keep_indices]
        self.metadata = [self.metadata[i] for i in keep_indices]

        import faiss
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(remaining_embeddings)
        logger.info(f"Removed {removed_count} chunks from '{source}', remaining: {self.size}")
        return removed_count

    def clear(self):
        """Clear all vectors and in-memory metadata."""
        import faiss
        self.index = faiss.IndexFlatIP(self.dimension)
        self.texts.clear()
        self.sources.clear()
        self.metadata.clear()
        logger.info("Vector store cleared")

    def get_sources(self) -> list[str]:
        return list(set(self.sources))
