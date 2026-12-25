"""
=============================================================
VidyaMantra — rag/chunker.py
=============================================================
Text chunking system for RAG.
Splits extracted document (PDF/PPTX) text into overlapping chunks
suitable for embedding and vector search.
Preserves Document ID, Filename, Page/Slide numbers, and Headings.
=============================================================
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from utils.helpers import logger


# ──────────────────────────────────────────────────────────
#  Chunk data structures
# ──────────────────────────────────────────────────────────
@dataclass
class TextChunk:
    """Represents a single text chunk with metadata."""
    text: str           # The chunk content
    index: int          # Position in the chunk sequence
    source: str         # Source filename
    start_char: int     # Start character position in original text
    end_char: int       # End character position in original text

    def __len__(self) -> int:
        return len(self.text)


@dataclass
class DocumentChunk:
    """
    Rich chunk representation for strict document grounding.
    Preserves document ID, filename, exact page or slide number,
    headings, and chunk ID.
    """
    chunk_id: str
    doc_id: str
    filename: str
    doc_type: str             # "pdf" or "pptx"
    page_or_slide: str        # e.g. "Page 3" or "Slide 4"
    page_or_slide_num: int    # 3 or 4
    text: str
    headings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "doc_type": self.doc_type,
            "page_or_slide": self.page_or_slide,
            "page_or_slide_num": self.page_or_slide_num,
            "text": self.text,
            "headings": self.headings,
            "metadata": self.metadata,
        }


# ──────────────────────────────────────────────────────────
#  Separators for recursive splitting
# ──────────────────────────────────────────────────────────
DEFAULT_SEPARATORS = [
    "\n\n\n",   # Major section breaks
    "\n\n",     # Paragraph breaks
    "\n",       # Line breaks
    ". ",       # Sentence endings
    "? ",       # Question endings
    "! ",       # Exclamation endings
    "; ",       # Semicolons
    ", ",       # Commas
    " ",        # Word boundaries
]


# ──────────────────────────────────────────────────────────
#  Chunking engine
# ──────────────────────────────────────────────────────────
def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    source: str = "unknown",
    separators: list[str] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping chunks using recursive splitting."""
    if not text or not text.strip():
        logger.warning("Empty text provided to chunker")
        return []

    if separators is None:
        separators = DEFAULT_SEPARATORS

    chunk_overlap = min(chunk_overlap, chunk_size // 2)

    raw_chunks = _recursive_split(text, chunk_size, separators)

    chunks: list[TextChunk] = []
    char_position = 0

    for i, raw_text in enumerate(raw_chunks):
        chunk = TextChunk(
            text=raw_text.strip(),
            index=i,
            source=source,
            start_char=char_position,
            end_char=char_position + len(raw_text),
        )
        if chunk.text:
            chunks.append(chunk)
        char_position += len(raw_text) - chunk_overlap

    if chunk_overlap > 0 and len(chunks) > 1:
        chunks = _add_overlap(text, chunks, chunk_overlap)

    return chunks


def chunk_pages_or_slides(
    items: list[dict],
    doc_id: str,
    filename: str,
    doc_type: str = "pdf",
    chunk_size: int = 700,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """
    Chunk page-by-page or slide-by-slide extracted content.
    Prevents chunk boundary leakage across pages or slides,
    ensuring citations accurately map to specific pages/slides.

    Parameters
    ----------
    items : list[dict]
        Each item has 'page_num' or 'slide_num', 'text', 'headings'.
    doc_id : str
        Unique document identifier.
    filename : str
        Source filename.
    doc_type : str
        "pdf" or "pptx".
    """
    all_doc_chunks: list[DocumentChunk] = []
    chunk_seq = 0

    for item in items:
        num = item.get("page_num") or item.get("slide_num") or 1
        prefix = "Page" if doc_type == "pdf" else "Slide"
        page_or_slide_label = f"{prefix} {num}"
        content = item.get("text", "").strip()
        headings = item.get("headings", [])

        if not content:
            continue

        # Split content of this single page/slide
        sub_chunks = chunk_text(
            text=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source=filename,
        )

        for sc_idx, sc in enumerate(sub_chunks):
            cid = f"{doc_id}_{doc_type}_{num}_c{sc_idx}"
            chunk_text_content = sc.text.strip()
            
            # Associate active section heading with chunk for richer retrieval context
            matched_headings = [h for h in headings if h.lower() in chunk_text_content.lower()]
            active_headings = matched_headings if matched_headings else headings

            doc_chunk = DocumentChunk(
                chunk_id=cid,
                doc_id=doc_id,
                filename=filename,
                doc_type=doc_type,
                page_or_slide=page_or_slide_label,
                page_or_slide_num=num,
                text=chunk_text_content,
                headings=active_headings,
                metadata={"sequence": chunk_seq}
            )
            all_doc_chunks.append(doc_chunk)
            chunk_seq += 1

    logger.info(f"Created {len(all_doc_chunks)} page-aware chunks for {filename} ({doc_type})")
    return all_doc_chunks


def _recursive_split(
    text: str,
    chunk_size: int,
    separators: list[str],
) -> list[str]:
    """Recursively split text using progressively weaker separators."""
    if len(text) <= chunk_size:
        return [text]

    best_sep = None
    for sep in separators:
        if sep in text:
            best_sep = sep
            break

    if best_sep is None:
        return _hard_split(text, chunk_size)

    parts = text.split(best_sep)
    result: list[str] = []
    current = ""

    for part in parts:
        candidate = current + best_sep + part if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                result.append(current)
            if len(part) > chunk_size:
                remaining_seps = separators[separators.index(best_sep) + 1:]
                if remaining_seps:
                    sub_parts = _recursive_split(part, chunk_size, remaining_seps)
                    result.extend(sub_parts)
                    current = ""
                else:
                    result.extend(_hard_split(part, chunk_size))
                    current = ""
            else:
                current = part

    if current:
        result.append(current)

    return result


def _hard_split(text: str, chunk_size: int) -> list[str]:
    """Hard-split text at exact character boundaries (last resort)."""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def _add_overlap(
    original_text: str,
    chunks: list[TextChunk],
    overlap: int,
) -> list[TextChunk]:
    """Re-create chunks with clean word-boundary overlap from the previous chunk."""
    for i in range(1, len(chunks)):
        prev_text = chunks[i - 1].text
        if len(prev_text) >= overlap:
            raw_overlap = prev_text[-overlap:]
            space_idx = raw_overlap.find(" ")
            if space_idx != -1 and space_idx < len(raw_overlap) - 1:
                overlap_text = raw_overlap[space_idx + 1:].strip()
            else:
                overlap_text = raw_overlap.strip()
            if overlap_text and not chunks[i].text.startswith(overlap_text):
                chunks[i].text = overlap_text + " " + chunks[i].text

    return chunks


def chunk_document(
    text: str,
    source: str = "document",
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Convenience wrapper returning plain strings for backwards compatibility."""
    chunks = chunk_text(
        text=text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        source=source,
    )
    return [c.text for c in chunks]
