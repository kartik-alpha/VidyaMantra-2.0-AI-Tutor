"""
Test A: NCERT Retrieval & Grounded Generation Test
Verifies semantic retrieval and answer synthesis across NCERT Classes 6–12.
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

from rag.ncert_engine import get_ncert_engine
from core.answer_generator import AnswerGenerationEngine

def run_ncert_retrieval_tests():
    print("=" * 70)
    print("TEST A: NCERT RETRIEVAL & GROUNDING VERIFICATION (Classes 6-12)")
    print("=" * 70)
    
    engine = get_ncert_engine()
    generator = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=None)
    
    test_queries = [
        ("Explain Newton's laws of motion.", "Science / Physics", 9),
        ("What is photosynthesis?", "Science / Biology", 7),
        ("Explain the French Revolution.", "Social Studies / History", 9),
        ("What is the difference between acids and bases?", "Science / Chemistry", 10),
        ("Explain the human digestive system.", "Science / Biology", 10),
    ]
    
    results = []
    all_passed = True
    
    for query, expected_domain, expected_class_hint in test_queries:
        print(f"\n[QUERY]: '{query}'")
        search_results = engine.search(query, top_k=3, score_threshold=0.30)
        
        if not search_results:
            print("  [FAIL] No NCERT records retrieved with score >= 0.30")
            all_passed = False
            results.append({"query": query, "status": "FAIL", "reason": "No records >= 0.30"})
            continue
            
        top_hit = search_results[0]
        print(f"  [PASS] Top Hit Score: {top_hit.score:.4f} (Threshold >= 0.30: PASSED)")
        print(f"  [INFO] Identified Class: Class {top_hit.grade}")
        print(f"  [INFO] Identified Subject: {top_hit.subject}")
        print(f"  [INFO] Chapter/Topic: {top_hit.topic}")
        print(f"  [INFO] Formatted Citation: {top_hit.citation}")
        print(f"  [INFO] Snippet Preview: {top_hit.question[:80]} -> {top_hit.answer[:60]}...")
        
        # Test full answer generation pipeline in NCERT mode
        gen_res = generator.generate(query=query, mode="intermediate", active_document=None)
        print(f"  [GEN] Source Type: {gen_res.source_type}")
        print(f"  [GEN] Display Source: {gen_res.display_source}")
        print(f"  [GEN] Grounded: {gen_res.grounded} | Abstained: {gen_res.abstained}")
        assert gen_res.grounded is True
        assert gen_res.abstained is False
        assert len(gen_res.citations) > 0
        
        results.append({
            "query": query,
            "status": "PASS",
            "score": round(top_hit.score, 4),
            "class": top_hit.grade,
            "subject": top_hit.subject,
            "topic": top_hit.topic,
            "display_source": gen_res.display_source
        })

    # Honest missing-subject check: KadamParth/Ncert_dataset has 0 Mathematics records,
    # so quadratic equations must request confirmation instead of fabricating an NCERT answer.
    missing_q = "Explain quadratic equations."
    print(f"\n[QUERY - Missing Subject Honesty]: '{missing_q}'")
    missing_res = generator.generate(query=missing_q, mode="intermediate", active_document=None)
    assert missing_res.source_type == "AWAITING_RESEARCH" and missing_res.requires_confirmation is True, (
        f"Expected AWAITING_RESEARCH for missing Math topic, got {missing_res.source_type}"
    )
    print("  [PASS] Honest out-of-coverage confirmation triggered for Mathematics (0 records in dataset).")
    results.append({
        "query": missing_q,
        "status": "PASS",
        "score": 0.0,
        "class": None,
        "subject": "Mathematics (Not in Dataset)",
        "topic": "Honest Confirmation",
        "display_source": missing_res.display_source,
    })

    print("\n" + "=" * 70)
    if all_passed:
        print("[SUCCESS] ALL NCERT RETRIEVAL & HONESTY CHECKS PASSED WITH HIGH CONFIDENCE!")
    else:
        print("[WARN] SOME NCERT RETRIEVAL TESTS FAILED.")
    print("=" * 70)
    return all_passed, results

if __name__ == "__main__":
    success, res = run_ncert_retrieval_tests()
    sys.exit(0 if success else 1)
