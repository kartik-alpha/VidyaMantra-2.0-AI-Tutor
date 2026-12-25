"""
=============================================================
VidyaMantra — rag/embedder.py
=============================================================
Embedding generation using sentence-transformers.

Converts text chunks into dense vector representations
suitable for semantic search in FAISS.
=============================================================
"""

from __future__ import annotations

import numpy as np
from typing import Union
import torch

from utils.helpers import logger, EMBEDDING_MODEL_NAME


# ──────────────────────────────────────────────────────────
#  Embedding model wrapper
# ──────────────────────────────────────────────────────────
class EmbeddingModel:
    """
    Wrapper around sentence-transformers for generating
    text embeddings.

    Uses 'all-MiniLM-L6-v2' by default — a lightweight model
    (80 MB) that produces 384-dimensional embeddings with
    excellent quality for semantic search.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        """
        Initialize the embedding model.

        Parameters
        ----------
        model_name : str
            sentence-transformers model identifier.
        """
        self.model_name = model_name
        self._model = None  # Lazy loading
        self._dimension: int | None = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def model(self):
        """Lazy-load the sentence-transformers model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            try:
                from sentence_transformers import SentenceTransformer
                # Keep one shared embedding model and place it on CUDA when the
                # installed Torch build can actually initialize the NVIDIA GPU.
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = SentenceTransformer(self.model_name, device=self.device)
                logger.info(f"Embedding execution device: {self._model.device}")
                try:
                    if hasattr(self._model, "get_embedding_dimension"):
                        self._dimension = int(self._model.get_embedding_dimension())
                    else:
                        self._dimension = int(self._model.get_sentence_embedding_dimension())
                except Exception:
                    self._dimension = 384
                logger.info(
                    f"Embedding model loaded — dimension: {self._dimension}"
                )
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
        return self._model

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimension is None:
            _ = self.model  # Trigger lazy load
        return self._dimension

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of text strings.

        Parameters
        ----------
        texts : list[str]
            List of text strings to embed.
        batch_size : int
            Encoding batch size (larger = faster but more memory).
        show_progress : bool
            Show progress bar during encoding.
        normalize : bool
            L2-normalize embeddings (recommended for cosine similarity).

        Returns
        -------
        np.ndarray
            Embedding matrix of shape (len(texts), dimension).
        """
        if not texts:
            logger.warning("No texts to embed")
            return np.array([])

        logger.info(f"Embedding {len(texts)} text chunks...")

        effective_batch_size = min(batch_size, 16) if self.device == "cuda" else batch_size
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=effective_batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
            )
        except torch.cuda.OutOfMemoryError:
            logger.warning("CUDA OOM during embeddings; retrying on CPU with smaller batches")
            self.model.to("cpu")
            self.device = "cpu"
            torch.cuda.empty_cache()
            embeddings = self.model.encode(
                texts, batch_size=max(1, min(batch_size, 8)),
                show_progress_bar=show_progress,
                normalize_embeddings=normalize, convert_to_numpy=True,
            )

        logger.info(
            f"Generated {embeddings.shape[0]} embeddings "
            f"(dim={embeddings.shape[1]})"
        )

        return embeddings.astype(np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """
        Embed a single query string.

        Parameters
        ----------
        query : str
            The search query to embed.
        normalize : bool
            L2-normalize the embedding.

        Returns
        -------
        np.ndarray
            Query embedding of shape (1, dimension).
        """
        embedding = self.model.encode(
            [query],
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return embedding.astype(np.float32)


# ──────────────────────────────────────────────────────────
#  Module-level convenience functions
# ──────────────────────────────────────────────────────────
_default_embedder: EmbeddingModel | None = None


def get_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> EmbeddingModel:
    """Get or create the default embedding model (singleton)."""
    global _default_embedder
    if _default_embedder is None or _default_embedder.model_name != model_name:
        _default_embedder = EmbeddingModel(model_name)
    return _default_embedder


def embed_chunks(
    chunks: list[str],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """
    Convenience function to embed a list of text chunks.

    Parameters
    ----------
    chunks : list[str]
    model_name : str

    Returns
    -------
    np.ndarray
    """
    embedder = get_embedder(model_name)
    return embedder.embed_texts(chunks)


def embed_query(
    query: str,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """
    Convenience function to embed a single query.

    Parameters
    ----------
    query : str
    model_name : str

    Returns
    -------
    np.ndarray
    """
    embedder = get_embedder(model_name)
    return embedder.embed_query(query)
