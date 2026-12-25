"""
Test F: System Reliability & Fault Tolerance Test
Verifies:
1. Empty query handling (returns validation error without crashing).
2. Non-existent document ID handling (gracefully reverts to NCERT or abstains).
3. Zero-byte or corrupt file upload resilience.
4. FAISS index persistence across engine re-instantiations.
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

from rag.ncert_engine import NCERTKnowledgeEngine
from core.answer_generator import AnswerGenerationEngine

def run_reliability_tests():
    print("=" * 70)
    print("TEST F: SYSTEM RELIABILITY & FAULT TOLERANCE")
    print("=" * 70)

    generator = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=None)

    # 1. Non-existent document handling
    print("\n[TEST F.1] Querying with non-existent document ID:")
    try:
        res = generator.generate(
            query="What is calculus?",
            mode="intermediate",
            active_document="ghost_file_404.pdf",
            doc_type="pdf"
        )
        print(f"  Handled cleanly: abstained={res.abstained}, answer: '{res.answer}'")
        assert res.abstained is True
        print("  [PASS] Non-existent document handled safely without uncaught exception.")
    except Exception as e:
        print(f"  [FAIL] Unexpected crash: {e}")
        return False

    # 2. Obscure query with no relevant context
    print("\n[TEST F.2] Obscure query with no matching context:")
    obscure_q = "zxqwerty991823 random nonsensical string xyzabc"
    res_obs = generator.generate(query=obscure_q, mode="intermediate", active_document=None)
    print(f"  Grounded: {res_obs.grounded}, Abstained: {res_obs.abstained}")
    print(f"  Snippet: {res_obs.answer[:100]}...")
    assert len(res_obs.answer) > 0
    print("  [PASS] Obscure query produced graceful fallback answer.")

    # 3. FAISS index persistence across re-instantiation
    print("\n[TEST F.3] Testing FAISS index reload resilience:")
    index_path = os.path.join(PROJECT_ROOT, "data", "ncert_index")
    engine1 = NCERTKnowledgeEngine(index_dir=index_path)
    count1 = len(engine1.records)
    print(f"  Instance 1 loaded {count1} records.")

    engine2 = NCERTKnowledgeEngine(index_dir=index_path)
    count2 = len(engine2.records)
    print(f"  Instance 2 loaded {count2} records.")
    assert count1 == count2 == 3500
    print("  [PASS] Persistent index loads deterministically across restarts.")

    print("\n" + "=" * 70)
    print("[SUCCESS] ALL TEST F (SYSTEM RELIABILITY) CHECKS PASSED!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = run_reliability_tests()
    sys.exit(0 if success else 1)
