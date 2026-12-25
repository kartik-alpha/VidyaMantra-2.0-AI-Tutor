"""
=============================================================
VidyaMantra — rag/retriever.py
=============================================================
End-to-end retrieval pipeline for uploaded documents (PDF / PPT / PPTX).
Orchestrates pdf_loader, pptx_loader, chunker, embedder, and vector_store.
Supports strict document isolation, page/slide metadata preservation,
and relevance threshold filtering.
=============================================================
"""

from __future__ import annotations
import uuid
from pathlib import Path
from utils.helpers import logger, FAISS_DIR
from rag.pdf_loader import extract_pdf_pages, load_pdf
from rag.pptx_loader import extract_pptx_slides, load_pptx
from rag.chunker import chunk_pages_or_slides, DocumentChunk
from rag.embedder import get_embedder, EmbeddingModel
from rag.vector_store import FAISSVectorStore, SearchResult


class RAGRetriever:
    """Full RAG retrieval pipeline for user-uploaded documents."""

    def __init__(self, embedding_model_name: str | None = None):
        self.embedder: EmbeddingModel = (
            get_embedder(embedding_model_name) if embedding_model_name else get_embedder()
        )
        self.vector_store: FAISSVectorStore | None = None
        self.loaded_sources: set[str] = set()
        self.doc_registry: dict[str, dict] = {}  # doc_id -> metadata

        # Try to auto-load index from disk
        try:
            if (FAISS_DIR / "index.faiss").exists():
                self.vector_store = FAISSVectorStore.load(FAISS_DIR)
                self.loaded_sources = set(self.vector_store.get_sources())
                logger.info(f"Auto-loaded document index with {len(self.loaded_sources)} files")
        except Exception as e:
            logger.warning(f"Could not auto-load FAISS index: {e}")

        logger.info("RAG Retriever initialized")

    def _ensure_store(self):
        """Create vector store if not yet initialized."""
        if self.vector_store is None:
            self.vector_store = FAISSVectorStore(dimension=self.embedder.dimension)

    def ingest_document(
        self,
        file_path: str,
        doc_id: str | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        force: bool = True,
    ) -> tuple[int, str]:
        """
        Ingest a PDF or PPT/PPTX document with strict page/slide preservation.

        Returns
        -------
        tuple[int, str]
            (number of chunks created, doc_id)
        """
        self._ensure_store()
        path = Path(file_path)
        source = path.name
        suffix = path.suffix.lower()

        if doc_id is None:
            doc_id = f"doc_{uuid.uuid4().hex[:8]}"

        # Prevent duplicate ingestion or re-ingest if forced
        if source in self.loaded_sources:
            if force:
                logger.info(f"'{source}' already exists — re-ingesting and updating vector index...")
                if self.vector_store:
                    self.vector_store.remove_source(source)
                self.loaded_sources.discard(source)
            else:
                logger.info(f"'{source}' already ingested — skipping")
                return 0, doc_id

        # Step 1: Extract pages/slides based on file type
        logger.info(f"[RAG] Ingesting document: {source} (type: {suffix})")
        if suffix == ".pdf":
            items = extract_pdf_pages(file_path)
            doc_type = "pdf"
        elif suffix in [".pptx", ".ppt"]:
            items = extract_pptx_slides(file_path)
            doc_type = "pptx"
        else:
            raise ValueError(f"Unsupported file format '{suffix}'. Supported formats: .pdf, .pptx, .ppt")

        if not items:
            logger.warning(f"No extractable text found in {source}")
            return 0, doc_id

        # Step 2: Page/slide-aware chunking
        doc_chunks: list[DocumentChunk] = chunk_pages_or_slides(
            items=items,
            doc_id=doc_id,
            filename=source,
            doc_type=doc_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not doc_chunks:
            logger.warning(f"No chunks produced from {source}")
            return 0, doc_id

        # Step 3: Embed chunks
        chunk_texts = [c.text for c in doc_chunks]
        embeddings = self.embedder.embed_texts(chunk_texts)

        # Step 4: Store with rich chunk metadata
        chunk_metas = [c.to_dict() for c in doc_chunks]
        self.vector_store.add(
            texts=chunk_texts,
            embeddings=embeddings,
            source=source,
            metadata=chunk_metas,
        )
        self.loaded_sources.add(source)
        self.doc_registry[doc_id] = {
            "doc_id": doc_id,
            "filename": source,
            "doc_type": doc_type,
            "chunk_count": len(doc_chunks),
            "pages_or_slides_count": len(items),
        }

        # Persist index
        try:
            self.vector_store.save(FAISS_DIR)
        except Exception as e:
            logger.error(f"Error persisting FAISS index: {e}")

        logger.info(f"[RAG] Ingested {len(doc_chunks)} chunks from '{source}' (doc_id: {doc_id})")
        return len(doc_chunks), doc_id

    def ingest_pdf(
        self,
        pdf_path: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        force: bool = True,
    ) -> int:
        """Backwards compatibility alias for ingest_document."""
        count, _ = self.ingest_document(
            file_path=pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force=force,
        )
        return count

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.30,
        filter_source: str | None = None,
        filter_doc_id: str | None = None,
    ) -> list[SearchResult]:
        """
        Retrieve chunks matching query.
        Applies relevance threshold and strict document filtering.
        For broad/summary queries, automatically increases top_k.
        """
        if self.vector_store is None or self.vector_store.size == 0:
            logger.info("No documents in vector store — skipping retrieval")
            return []

        # Detect broad/summary or multi-page architectural queries that need broader coverage
        q_low = query.lower()
        is_broad = any(w in q_low for w in [
            "summarize", "summary", "overview", "complete", "entire", "all",
            "explain this", "what is this", "about this", "whole",
            "everything", "full", "describe the document", "describe this",
            "explain the pdf", "explain this pdf", "explain the ppt", "explain this ppt",
            "architecture", "system design", "methodology", "workflow", "pipeline",
        ])
        effective_top_k = max(top_k, 10) if is_broad else top_k

        # Contextual query expansion for academic/synopsis structural and architectural queries
        query_to_embed = query
        if any(w in q_low for w in ["architect", "system design", "methodology", "workflow", "pipeline", "how does it work"]):
            query_to_embed = f"{query} methodology pipeline system architecture block diagram workflow"
        elif any(w in q_low for w in ["objective", "aim", "purpose", "goal"]):
            query_to_embed = f"{query} project objectives aim purpose goals"
        elif any(w in q_low for w in ["conclusion", "result", "outcome", "finding"]):
            query_to_embed = f"{query} results conclusion findings outcome performance"
        elif any(w in q_low for w in ["limitation", "constraint", "challenge", "drawback"]):
            query_to_embed = f"{query} limitations constraints challenges scope future"
        elif is_broad:
            query_to_embed = f"{query} introduction objective methodology technology results conclusion"

        query_embedding = self.embedder.embed_query(query_to_embed)
        results = self.vector_store.search(
            query_embedding,
            top_k=effective_top_k,
            score_threshold=score_threshold,
            filter_source=filter_source,
            filter_doc_id=filter_doc_id,
            query_text=query,
        )
        logger.info(
            f"Retrieved {len(results)} document chunks (threshold={score_threshold}, "
            f"filter_source={filter_source}) for query: '{query[:45]}...'"
        )
        return results

    def retrieve_texts(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.30,
        filter_source: str | None = None,
    ) -> list[str]:
        """Convenience: retrieve just text strings above threshold."""
        results = self.retrieve(
            query,
            top_k=top_k,
            score_threshold=score_threshold,
            filter_source=filter_source,
        )
        return [r.text for r in results]

    def has_documents(self) -> bool:
        return self.vector_store is not None and self.vector_store.size > 0

    def remove_document(self, source: str) -> int:
        """
        Permanently remove a document's chunks and vectors from FAISS index and persist to disk.
        Returns the number of chunks removed.
        """
        if not source:
            return 0
        removed = 0
        if self.vector_store is not None:
            removed = self.vector_store.remove_source(source)
            try:
                self.vector_store.save(FAISS_DIR)
            except Exception as e:
                logger.error(f"Error persisting FAISS index after removing '{source}': {e}")
                raise
        self.loaded_sources.discard(source)
        self.doc_registry = {
            did: meta for did, meta in self.doc_registry.items()
            if meta.get("filename") != source
        }
        logger.info(f"[RAG] Permanently deleted '{source}' ({removed} chunks removed from vector index)")
        return removed

    def get_stats(self) -> dict:
        return {
            "total_chunks": self.vector_store.size if self.vector_store else 0,
            "sources": list(self.loaded_sources),
            "embedding_model": self.embedder.model_name,
            "embedding_dim": self.embedder.dimension if self.vector_store else "N/A",
        }

    def clear(self):
        """Clear all ingested document vectors and metadata."""
        if self.vector_store:
            self.vector_store.clear()
            try:
                for fn in ["index.faiss", "metadata.json"]:
                    p = FAISS_DIR / fn
                    if p.exists():
                        p.unlink()
            except Exception as e:
                logger.error(f"Could not remove files from disk during clear: {e}")
        self.loaded_sources.clear()
        self.doc_registry.clear()
        logger.info("Document retriever cleared")
