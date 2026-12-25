"""
=============================================================
VidyaMantra — rag/pdf_loader.py
=============================================================
PDF text extraction using pdfplumber (primary) with pypdf
as fallback. Preserves page numbers, headings, tables,
and layout metadata for high-precision RAG citations.
=============================================================
"""

from __future__ import annotations
import re
from pathlib import Path
from utils.helpers import logger, clean_text


def _detect_headings(text: str) -> list[str]:
    """Detect potential headings in page text."""
    headings = []
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines:
        # Short lines in title case or uppercase or starting with numbering
        if len(line) < 80 and (
            line.isupper()
            or line.istitle()
            or re.match(r"^(Chapter|Section|\d+(\.\d+)*)\s+", line, re.IGNORECASE)
        ):
            headings.append(line)
    return headings[:5]


def _format_table_markdown(table: list[list[str | None]]) -> str:
    """Convert extracted table grid into clean markdown table text."""
    if not table or not any(table):
        return ""
    rows = []
    for r in table:
        cleaned_cells = [str(c).replace("\n", " ").strip() if c is not None else "" for c in r]
        if any(cleaned_cells):
            rows.append("| " + " | ".join(cleaned_cells) + " |")
    if not rows:
        return ""
    if len(rows) > 1:
        # Add separator after header
        col_count = len(table[0])
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        rows.insert(1, separator)
    return "\n".join(rows)


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    Extract structured page-by-page content from a PDF file.

    Returns
    -------
    list[dict]
        Each item is a dict:
        {
            "page_num": int (1-based),
            "text": str,
            "headings": list[str],
            "tables": list[str] (markdown representations)
        }
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {pdf_path}")
    if path.stat().st_size == 0:
        raise ValueError(f"The PDF file '{path.name}' is empty (0 bytes).")

    pages: list[dict] = []

    # 1. Try pdfplumber
    # On Windows, importing pdfplumber before pyarrow/datasets can trigger an
    # access violation (0xC0000005) inside pyarrow initialization when
    # sentence_transformers is later loaded. Pre-importing pyarrow prevents it.
    try:
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            pass
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            total_pages = len(pdf.pages)
            for i, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                tables_md = []
                try:
                    raw_tables = page.extract_tables() or []
                    for t in raw_tables:
                        t_md = _format_table_markdown(t)
                        if t_md:
                            tables_md.append(t_md)
                except Exception:
                    pass

                full_page_content = page_text
                if tables_md:
                    full_page_content += "\n\nTables:\n" + "\n\n".join(tables_md)

                cleaned = clean_text(full_page_content)
                if cleaned:
                    pages.append({
                        "page_num": i,
                        "text": cleaned,
                        "headings": _detect_headings(page_text),
                        "tables": tables_md
                    })
        if pages:
            logger.info(f"Extracted {len(pages)} pages with pdfplumber from {path.name}")
            return pages
    except Exception as e:
        logger.warning(f"pdfplumber extraction failed for {path.name}: {e}. Trying pypdf fallback...")

    # 2. Fallback to pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            cleaned = clean_text(text)
            if cleaned:
                pages.append({
                    "page_num": i,
                    "text": cleaned,
                    "headings": _detect_headings(text),
                    "tables": []
                })
        if pages:
            logger.info(f"Extracted {len(pages)} pages with pypdf from {path.name}")
            return pages
    except Exception as e:
        logger.error(f"pypdf extraction failed for {path.name}: {e}")
        raise ValueError(f"Could not extract text from {path.name}: {e}")

    if not pages:
        raise ValueError(
            f"No text extracted from '{path.name}'. The PDF may be scanned/image-only or password-protected."
        )

    return pages


def load_pdf(pdf_path: str) -> str:
    """
    Extract all text from a PDF file as a single combined string.
    Maintains full backwards compatibility with legacy callers.
    """
    pages = extract_pdf_pages(pdf_path)
    combined = "\n\n".join([f"--- Page {p['page_num']} ---\n{p['text']}" for p in pages])
    return combined


def load_multiple_pdfs(pdf_paths: list[str]) -> dict[str, str]:
    """Extract text from multiple PDF files."""
    results: dict[str, str] = {}
    for path in pdf_paths:
        try:
            results[Path(path).name] = load_pdf(path)
        except Exception as e:
            logger.error(f"Failed to process {path}: {e}")
    return results
