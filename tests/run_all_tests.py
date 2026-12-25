"""
VidyaMantra 2.0 Master Verification Test Suite
Executes Tests A through F sequentially and produces a unified report.
"""
import sys
import os
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from tests.test_ncert_retrieval import run_ncert_retrieval_tests
from tests.test_document_rag import run_document_rag_tests
from tests.test_source_isolation import run_source_isolation_tests
from tests.test_personalization import run_personalization_tests
from tests.test_generation_config import run_generation_config_tests
from tests.test_system_reliability import run_reliability_tests

def run_suite():
    print("#" * 78)
    print("VIDYAMANTRA 2.0 - MASTER VERIFICATION TEST SUITE (TESTS A THROUGH F)")
    print("#" * 78)
    
    suite_start = time.time()
    test_results = {}
    
    # ── TEST A: NCERT RETRIEVAL ──
    try:
        t0 = time.time()
        ok_a, _ = run_ncert_retrieval_tests()
        test_results["TEST A (NCERT Retrieval Classes 6-12)"] = ("PASSED" if ok_a else "FAILED", time.time() - t0)
    except Exception as e:
        test_results["TEST A (NCERT Retrieval Classes 6-12)"] = (f"ERROR: {e}", 0)

    # ── TEST B: DOCUMENT RAG & ABSTENTION ──
    try:
        t0 = time.time()
        ok_b = run_document_rag_tests()
        test_results["TEST B (Document RAG & Abstention)"] = ("PASSED" if ok_b else "FAILED", time.time() - t0)
    except Exception as e:
        test_results["TEST B (Document RAG & Abstention)"] = (f"ERROR: {e}", 0)

    # ── TEST C: STRICT SOURCE ISOLATION ──
    try:
        t0 = time.time()
        ok_c = run_source_isolation_tests()
        test_results["TEST C (Strict Source Isolation)"] = ("PASSED" if ok_c else "FAILED", time.time() - t0)
    except Exception as e:
        test_results["TEST C (Strict Source Isolation)"] = (f"ERROR: {e}", 0)

    # ── TEST D: PERSONALIZATION ENGINE ──
    try:
        t0 = time.time()
        ok_d = run_personalization_tests()
        test_results["TEST D (Personalization & Learning Modes)"] = ("PASSED" if ok_d else "FAILED", time.time() - t0)
    except Exception as e:
        test_results["TEST D (Personalization & Learning Modes)"] = (f"ERROR: {e}", 0)

    # ── TEST E: GENERATION CONFIGURATION ──
    try:
        t0 = time.time()
        ok_e = run_generation_config_tests()
        test_results["TEST E (Generation Config & Hot-Reload)"] = ("PASSED" if ok_e else "FAILED", time.time() - t0)
    except Exception as e:
        test_results["TEST E (Generation Config & Hot-Reload)"] = (f"ERROR: {e}", 0)

    # ── TEST F: SYSTEM RELIABILITY ──
    try:
        t0 = time.time()
        ok_f = run_reliability_tests()
        test_results["TEST F (System Reliability & Resilience)"] = ("PASSED" if ok_f else "FAILED", time.time() - t0)
    except Exception as e:
        test_results["TEST F (System Reliability & Resilience)"] = (f"ERROR: {e}", 0)

    total_dur = time.time() - suite_start
    
    # ── SUMMARY REPORT ──
    print("\n" + "#" * 78)
    print("MASTER TEST SUITE EXECUTION SUMMARY")
    print("#" * 78)
    print(f"{'Test Module':<45} | {'Outcome':<12} | {'Duration'}")
    print("-" * 78)
    
    all_passed = True
    for test_name, (outcome, dur) in test_results.items():
        status_icon = "[PASS]" if outcome == "PASSED" else "[FAIL]"
        print(f"{test_name:<45} | {status_icon} {outcome:<6} | {dur:.2f}s")
        if outcome != "PASSED":
            all_passed = False
            
    print("-" * 78)
    print(f"Total Execution Time: {total_dur:.2f}s")
    if all_passed:
        print("[ALL TESTS VERIFIED] 100% OF TESTS PASSED WITH STRICT ARCHITECTURAL CONFORMANCE!")
    else:
        print("[FAILURES DETECTED] Please review error messages above.")
    print("#" * 78)
    
    return all_passed

if __name__ == "__main__":
    success = run_suite()
    sys.exit(0 if success else 1)
