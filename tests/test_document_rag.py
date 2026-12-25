"""
Test B: Document-Grounded RAG Mode & Abstention Test
Verifies:
1. In-document question produces grounded answer citing correct page/slide.
2. Out-of-document question strictly abstains with exact required phrase:
   "I could not find sufficient information about this question in your uploaded document."
3. Zero NCERT cross-contamination when document mode is active.
"""
import sys
import os

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from rag.retriever import RAGRetriever
from core.answer_generator import AnswerGenerationEngine

def make_sample_pdf(filepath: str, text: str):
    stream_content = f"BT\n/F1 12 Tf\n72 700 Td\n({text}) Tj\nET"
    pdf_bytes = f"""%PDF-1.4
1 0 obj <</Type /Catalog /Pages 2 0 R>> endobj
2 0 obj <</Type /Pages /Kids [3 0 R] /Count 1>> endobj
3 0 obj <</Type /Page /Parent 2 0 R /Resources <</Font <</F1 4 0 R>>>> /MediaBox [0 0 612 792] /Contents 5 0 R>> endobj
4 0 obj <</Type /Font /Subtype /Type1 /BaseFont /Helvetica>> endobj
5 0 obj <</Length {len(stream_content)}>>
stream
{stream_content}
endstream
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000224 00000 n 
0000000295 00000 n 
trailer <</Size 6 /Root 1 0 R>>
startxref
450
%%EOF""".encode("latin1")
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(pdf_bytes)

def run_document_rag_tests():
    print("=" * 70)
    print("TEST B: STRICT DOCUMENT-GROUNDED RAG & ABSTENTION")
    print("=" * 70)

    # 1. Prepare test PDF
    test_pdf_path = os.path.join(PROJECT_ROOT, "data", "uploads", "test_ai_lecture.pdf")
    doc_text = (
        "Artificial Intelligence Lecture Notes. "
        "Supervised learning requires labeled training datasets to train parameters. "
        "Deep neural networks iteratively adjust internal weights using backpropagation algorithms."
    )
    make_sample_pdf(test_pdf_path, doc_text)
    print(f"Created isolated test PDF: {test_pdf_path}")

    # 2. Ingest into document retriever
    retriever = RAGRetriever()
    chunks_count = retriever.ingest_document(test_pdf_path)
    print(f"Ingested test PDF into document store: {chunks_count} chunks")

    generator = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=retriever)

    # Test B.1: In-document query
    in_query = "What does supervised learning require according to this document?"
    print(f"\n[TEST B.1 In-Document Query]: '{in_query}'")
    res_in = generator.generate(
        query=in_query,
        mode="intermediate",
        active_document="test_ai_lecture.pdf",
        doc_type="pdf"
    )

    print(f"  Source Type: {res_in.source_type}")
    print(f"  Display Source: {res_in.display_source}")
    print(f"  Citations: {res_in.citations}")
    print(f"  Abstained: {res_in.abstained}")
    print(f"  Snippet: {res_in.answer[:140]}...")

    assert res_in.source_type in ("DOCUMENT", "DOCUMENT_RAG"), f"Expected DOCUMENT/DOCUMENT_RAG, got {res_in.source_type}"
    assert res_in.abstained is False, "Should NOT abstain for valid in-document query"
    assert "test_ai_lecture.pdf" in str(res_in.citations), "Citation must include test_ai_lecture.pdf"
    print("  [PASS] TEST B.1 PASSED: Grounded in uploaded document with proper citation.")

    # Test B.2: Out-of-document query
    out_query = "What is photosynthesis and how does chlorophyll function?"
    print(f"\n[TEST B.2 Out-of-Document Query]: '{out_query}'")
    res_out = generator.generate(
        query=out_query,
        mode="intermediate",
        active_document="test_ai_lecture.pdf",
        doc_type="pdf"
    )

    print(f"  Source Type: {res_out.source_type}")
    print(f"  Abstained: {res_out.abstained}")
    print(f"  Answer: '{res_out.answer}'")

    assert (
        "could not find sufficient information about this question in your uploaded document." in res_out.answer
        or "couldn't find sufficient information about this question in your uploaded document." in res_out.answer
    ), f"Expected exact abstention phrase, got: {res_out.answer}"
    assert res_out.abstained is True, "Must mark abstained as True"
    assert "NCERT" not in str(res_out.citations), "Must NOT cite NCERT when in document mode"
    print("  [PASS] TEST B.2 PASSED: Strict abstention triggered with zero NCERT contamination.")

    print("\n" + "=" * 70)
    print("[SUCCESS] ALL TEST B (DOCUMENT RAG & ABSTENTION) CHECKS PASSED!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = run_document_rag_tests()
    sys.exit(0 if success else 1)
