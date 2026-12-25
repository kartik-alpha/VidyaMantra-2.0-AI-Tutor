"""
Test C: Strict Knowledge Source Isolation Test
Verifies:
1. When Document Mode is active:
   - Queries matching document retrieve strictly from document.
   - Queries outside document (e.g. quantum physics) trigger strict abstention.
   - NCERT is completely barred from execution.
2. When Document is detached:
   - System immediately switches back to NCERT mode.
   - NCERT physics records are successfully retrieved and utilized.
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

def run_source_isolation_tests():
    print("=" * 70)
    print("TEST C: STRICT KNOWLEDGE SOURCE ISOLATION")
    print("=" * 70)

    retriever = RAGRetriever()
    generator = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=retriever)

    # Step 1: Query with document active
    active_doc = "test_ai_lecture.pdf"
    print(f"\n[PHASE 1] Active Document Mode: '{active_doc}'")
    
    # Query A: In document
    q_in = "What is machine learning according to this document?"
    res_in = generator.generate(query=q_in, mode="intermediate", active_document=active_doc, doc_type="pdf")
    print(f"  Q: '{q_in}'")
    print(f"  Source Type: {res_in.source_type} (Abstained: {res_in.abstained})")
    assert res_in.source_type in ("DOCUMENT", "DOCUMENT_RAG")
    assert res_in.abstained is False
    print("  [PASS] Successfully retrieved from isolated document.")

    # Query B: Academic question NOT in document (Quantum Physics)
    q_out = "Explain the fundamental principles of quantum physics and wave-particle duality."
    res_out = generator.generate(query=q_out, mode="intermediate", active_document=active_doc, doc_type="pdf")
    print(f"\n  Q: '{q_out}' (Document does not contain physics)")
    print(f"  Source Type: {res_out.source_type} (Abstained: {res_out.abstained})")
    print(f"  Response: '{res_out.answer}'")
    assert res_out.abstained is True
    assert (
        "could not find sufficient information about this question in your uploaded document." in res_out.answer
        or "couldn't find sufficient information about this question in your uploaded document." in res_out.answer
    ), f"Expected exact abstention phrase, got: {res_out.answer}"
    assert "NCERT" not in str(res_out.citations)
    print("  [PASS] Zero NCERT leakage while document is active: Abstention triggered.")

    # Step 2: Detach document (Back to NCERT Mode)
    print(f"\n[PHASE 2] Detaching document -> Switched to NCERT Mode (active_document=None)")
    res_ncert = generator.generate(query="Explain Newton's laws of motion.", mode="intermediate", active_document=None)
    print(f"  Q: 'Explain Newton\\'s laws of motion.'")
    print(f"  Source Type: {res_ncert.source_type}")
    print(f"  Display Source: {res_ncert.display_source}")
    print(f"  Citations: {res_ncert.citations}")
    assert res_ncert.source_type in ("NCERT", "NCERT_KNOWLEDGE")
    assert res_ncert.abstained is False
    assert len(res_ncert.citations) > 0
    print("  [PASS] NCERT retrieval seamlessly active after document detachment.")

    print("\n" + "=" * 70)
    print("[SUCCESS] ALL TEST C (STRICT SOURCE ISOLATION) CHECKS PASSED!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = run_source_isolation_tests()
    sys.exit(0 if success else 1)
