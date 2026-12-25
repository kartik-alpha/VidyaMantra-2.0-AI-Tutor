"""
=============================================================
VidyaMantra — rag/pptx_loader.py
=============================================================
PowerPoint (PPT/PPTX) presentation extraction using python-pptx.
Preserves slide numbers, slide titles, tables, bullet points,
and speaker notes for fine-grained presentation RAG.
=============================================================
"""

from __future__ import annotations
from pathlib import Path
from utils.helpers import logger, clean_text


def _extract_shape_text(shape) -> str:
    """Recursively or directly extract text from a PPT shape or table."""
    text_parts = []
    if shape.has_text_frame:
        for paragraph in shape.text_frame.paragraphs:
            p_text = "".join(run.text for run in paragraph.runs).strip()
            if p_text:
                text_parts.append(p_text)
    elif shape.has_table:
        table_rows = []
        table = shape.table
        for row in table.rows:
            cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
            if any(cells):
                table_rows.append("| " + " | ".join(cells) + " |")
        if table_rows:
            if len(table_rows) > 1:
                col_count = len(table.columns)
                sep = "| " + " | ".join(["---"] * col_count) + " |"
                table_rows.insert(1, sep)
            text_parts.append("\n" + "\n".join(table_rows))
    return "\n".join(text_parts)


def extract_pptx_slides(pptx_path: str) -> list[dict]:
    """
    Extract structured slide-by-slide content from a PPT/PPTX presentation.

    Returns
    -------
    list[dict]
        Each item is a dict:
        {
            "slide_num": int (1-based),
            "title": str,
            "text": str,
            "headings": list[str],
            "tables": list[str]
        }
    """
    path = Path(pptx_path)
    if not path.exists():
        raise FileNotFoundError(f"Presentation not found: {pptx_path}")

    suffix = path.suffix.lower()
    if suffix not in [".pptx", ".ppt"]:
        raise ValueError(f"Not a supported PowerPoint file: {pptx_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"The presentation file '{path.name}' is empty (0 bytes).")

    try:
        from pptx import Presentation
    except ImportError:
        raise ImportError(
            "python-pptx is not installed. Install via: pip install python-pptx"
        )

    try:
        prs = Presentation(str(path))
    except Exception as e:
        logger.error(f"Failed to open presentation {path.name}: {e}")
        raise ValueError(
            f"Could not read presentation '{path.name}'. Ensure it is a valid, uncorrupted PPTX file: {e}"
        )

    slides: list[dict] = []
    for i, slide in enumerate(prs.slides, start=1):
        slide_title = ""
        slide_text_parts: list[str] = []
        tables: list[str] = []

        # Check for slide title shape
        if slide.shapes.title and slide.shapes.title.has_text_frame:
            slide_title = slide.shapes.title.text.strip()

        # Extract text from all other shapes
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            txt = _extract_shape_text(shape)
            if txt:
                if shape.has_table:
                    tables.append(txt)
                slide_text_parts.append(txt)

        # Also extract speaker notes if present
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_text_parts.append(f"Notes: {notes}")

        combined_text = "\n".join(slide_text_parts)
        if slide_title:
            combined_text = f"Title: {slide_title}\n" + combined_text

        cleaned = clean_text(combined_text)
        if cleaned:
            slides.append({
                "slide_num": i,
                "title": slide_title or f"Slide {i}",
                "text": cleaned,
                "headings": [slide_title] if slide_title else [f"Slide {i}"],
                "tables": tables
            })

    if not slides:
        raise ValueError(f"No extractable text found in '{path.name}'. The presentation slides may be blank or images-only.")

    logger.info(f"Extracted {len(slides)} slides from {path.name}")
    return slides


def load_pptx(pptx_path: str) -> str:
    """
    Extract all text from a PPT/PPTX file as a single combined string.
    """
    slides = extract_pptx_slides(pptx_path)
    combined = "\n\n".join([f"--- Slide {s['slide_num']}: {s['title']} ---\n{s['text']}" for s in slides])
    return combined
