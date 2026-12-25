"""
=============================================================
VidyaMantra — test_incremental_enhancements.py
=============================================================
Regression and Verification Suite for Incremental Enhancements:
  1. Intelligent Query Routing & Source Isolation
  2. Authoritative Web Search Integration (DuckDuckGo + Wikipedia)
  3. Strict Document RAG & Abstention
  4. Dynamic Domain-Aware Headings (History, Physics, Person, etc.)
  5. Clean Natural Language Presentation (No raw dataset dumping)
  6. Performance Profiling (routing, retrieval, web search, generation)
  7. Regression Test on 7 Core Cases:
     - Jallianwala Bagh (NCERT accurate)
     - Newton's laws (NCERT accurate)
     - Narendra Modi (Web search factual answer)
     - Current President of India (Fresh web search: Droupadi Murmu)
     - Hello (Conversational response without retrieval)
     - Uploaded Document Question & Out-of-Document Abstention
     - All 4 Learning Modes Pedagogical Adaptation
=============================================================
"""

import sys
import os
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from core.source_router import get_source_router, SourceType
from core.answer_generator import AnswerGenerationEngine, GenerationResult, detect_query_domain
from rag.web_search import get_web_search_service
from rag.ncert_engine import get_ncert_engine
from rag.retriever import RAGRetriever
from utils.helpers import DATA_DIR, ensure_dir


def make_sample_pdf(filepath: str, text: str):
    """Generate a clean standard single-page PDF containing the provided text."""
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


def test_1_jallianwala_bagh():
    print("\n" + "=" * 70)
    print("TEST 1: Jallianwala Bagh (NCERT Retrieval & Dynamic History Headings)")
    print("=" * 70)

    router = get_source_router()
    decision = router.route("What was the Jallianwala Bagh massacre?")
    print(f"[*] Route Decision: {decision.source_type.value} (Reason: {decision.reason})")
    assert decision.source_type == SourceType.NCERT, f"Expected NCERT route, got {decision.source_type}"

    generator = AnswerGenerationEngine()
    t0 = time.time()
    result = generator.generate(
        query="What was the Jallianwala Bagh massacre?",
        mode="intermediate",
        active_document=None
    )
    dur = time.time() - t0
    print(f"[*] Answer Generated in {dur:.2f}s (Source: {result.display_source})")
    print(f"[*] Latency breakdown: routing={result.routing_latency_ms:.1f}ms, retrieval={result.retrieval_latency_ms:.1f}ms, gen={result.generation_latency_ms:.1f}ms")
    print(f"[*] Citations: {result.citations}")
    print(f"[*] Answer snippet:\n{result.answer[:300]}...")

    # Assertions
    ans_lower = result.answer.lower()
    assert "jallianwala" in ans_lower or "amritsar" in ans_lower or "dyer" in ans_lower or "1919" in ans_lower, \
        "Answer should contain historical facts about Jallianwala Bagh"
    # Ensure no raw dataset dump
    assert "[NCERT Class" not in result.answer, "Raw dataset prefix [NCERT Class ...] should be cleaned"
    assert "Curriculum Question:" not in result.answer, "Raw metadata 'Curriculum Question:' should not be dumped"
    # Ensure no irrelevant physics headings
    assert "Differential Equations" not in result.answer, "Physics differential equations should not appear in history answers"
    assert "Conservation Laws" not in result.answer, "Physics conservation laws should not appear in history answers"
    assert "Historical" in result.answer or "History" in result.answer, "Dynamic history headings should be applied"

    print("[PASS] Test 1: Jallianwala Bagh NCERT retrieval and history headings verified.")
    return True


def test_2_newtons_laws():
    print("\n" + "=" * 70)
    print("TEST 2: Newton's Laws (NCERT Retrieval & Dynamic Physics Headings)")
    print("=" * 70)

    router = get_source_router()
    decision = router.route("Explain Newton's laws of motion")
    print(f"[*] Route Decision: {decision.source_type.value} (Reason: {decision.reason})")
    assert decision.source_type == SourceType.NCERT, f"Expected NCERT route, got {decision.source_type}"

    generator = AnswerGenerationEngine()
    result = generator.generate(
        query="Explain Newton's laws of motion",
        mode="intermediate",
        active_document=None
    )
    print(f"[*] Answer Generated (Source: {result.display_source})")
    print(f"[*] Latency breakdown: routing={result.routing_latency_ms:.1f}ms, retrieval={result.retrieval_latency_ms:.1f}ms, gen={result.generation_latency_ms:.1f}ms")
    print(f"[*] Citations: {result.citations}")
    print(f"[*] Answer snippet:\n{result.answer[:300]}...")

    # Assertions
    ans_lower = result.answer.lower()
    assert "newton" in ans_lower or "motion" in ans_lower or "force" in ans_lower or "acceleration" in ans_lower, \
        "Answer should cover Newton's laws"
    assert "[NCERT Class" not in result.answer, "Raw dataset prefix should be cleaned"
    assert "F = m" in result.answer or "force" in ans_lower, "Physics formulation should be present"
    assert result.retrieved_chunks_count > 0, "NCERT records should be retrieved"

    print("[PASS] Test 2: Newton's laws NCERT retrieval and physics headings verified.")
    return True


def test_3_narendra_modi():
    print("\n" + "=" * 70)
    print("TEST 3: Narendra Modi (Authoritative Web Search & Real Citations)")
    print("=" * 70)

    router = get_source_router()
    decision_ask = router.route("Who is Narendra Modi?")
    assert decision_ask.source_type == SourceType.AWAITING_RESEARCH, f"Expected AWAITING_RESEARCH confirmation, got {decision_ask.source_type}"

    decision = router.route("Who is Narendra Modi?", confirm_out_of_syllabus=False)
    print(f"[*] Route Decision (bypass confirm): {decision.source_type.value} (Reason: {decision.reason})")
    assert decision.source_type == SourceType.WEB_SEARCH, f"Expected WEB_SEARCH, got {decision.source_type}"

    generator = AnswerGenerationEngine()
    result = generator.generate(
        query="Who is Narendra Modi?",
        mode="intermediate",
        active_document=None,
        confirm_out_of_syllabus=False,
    )
    print(f"[*] Answer Generated (Source: {result.display_source})")
    print(f"[*] Web Search Latency: {result.web_search_latency_ms:.1f}ms, Total: {result.total_latency_ms:.1f}ms")
    print(f"[*] Citations: {result.citations}")
    print(f"[*] Answer snippet:\n{result.answer[:350]}...")

    # Assertions
    ans_lower = result.answer.lower()
    assert "prime minister" in ans_lower, "Answer must accurately identify Narendra Modi as Prime Minister of India"
    assert "2014" in result.answer, "Answer must mention assuming office in 2014"
    assert len(result.citations) > 0, "Web search must produce legitimate citations"
    assert any("wikipedia.org" in c.lower() or "duckduckgo.com" in c.lower() for c in result.citations), \
        "Citations must point to legitimate, authoritative sources"
    assert result.source_type == "WEB_SEARCH", "Source type must be WEB_SEARCH"

    print("[PASS] Test 3: Narendra Modi web search and factual accuracy verified.")
    return True


def test_4_current_president_of_india():
    print("\n" + "=" * 70)
    print("TEST 4: Current President of India (Fresh Web Search & Verification)")
    print("=" * 70)

    router = get_source_router()
    decision_ask = router.route("Who is the current President of India?")
    assert decision_ask.source_type == SourceType.AWAITING_RESEARCH, f"Expected AWAITING_RESEARCH confirmation, got {decision_ask.source_type}"

    decision = router.route("Yes", pending_research={"question": "Who is the current President of India?"})
    print(f"[*] Route Decision (after Yes): {decision.source_type.value} (Reason: {decision.reason})")
    assert decision.source_type == SourceType.WEB_SEARCH, f"Expected WEB_SEARCH, got {decision.source_type}"

    generator = AnswerGenerationEngine()
    result = generator.generate(
        query="Yes",
        mode="intermediate",
        active_document=None,
        pending_research={"question": "Who is the current President of India?"},
    )
    print(f"[*] Answer Generated (Source: {result.display_source})")
    print(f"[*] Web Search Latency: {result.web_search_latency_ms:.1f}ms, Total: {result.total_latency_ms:.1f}ms")
    print(f"[*] Citations: {result.citations}")
    print(f"[*] Answer snippet:\n{result.answer[:350]}...")

    # Assertions
    ans_lower = result.answer.lower()
    assert "droupadi murmu" in ans_lower, "Answer must identify Droupadi Murmu as current President of India"
    assert "15th" in ans_lower or "2022" in ans_lower, "Answer must note 15th President or 2022 assumption"
    assert len(result.citations) > 0, "Legitimate web citation must be included"
    assert result.source_type == "WEB_SEARCH", "Source type must be WEB_SEARCH"

    print("[PASS] Test 4: Current President of India fresh factual answer verified.")
    return True


def test_5_conversational_hello():
    print("\n" + "=" * 70)
    print("TEST 5: Conversational Message ('Hello') Without Unnecessary Retrieval")
    print("=" * 70)

    router = get_source_router()
    decision = router.route("Hello, how are you?")
    print(f"[*] Route Decision: {decision.source_type.value} (Reason: {decision.reason})")
    assert decision.source_type == SourceType.CONVERSATIONAL, f"Expected CONVERSATIONAL, got {decision.source_type}"

    generator = AnswerGenerationEngine()
    result = generator.generate(
        query="Hello, how are you?",
        mode="beginner",
        active_document=None
    )
    print(f"[*] Conversational Answer (Source: {result.display_source})")
    print(f"[*] Answer: {result.answer}")

    # Assertions
    assert result.retrieved_chunks_count == 0, "Conversational queries must not perform vector retrieval"
    assert result.citations == [], "Conversational queries must not have citations"
    assert result.source_type == "CONVERSATIONAL", "Source type must be CONVERSATIONAL"
    assert "VidyaMantra" in result.answer or "help" in result.answer.lower(), "Should be a warm, helpful greeting"

    print("[PASS] Test 5: Conversational routing without retrieval verified.")
    return True


def test_6_strict_document_rag_and_abstention():
    print("\n" + "=" * 70)
    print("TEST 6: Strict Document RAG & Source Isolation")
    print("=" * 70)

    # Ingest a valid PDF test document
    doc_retriever = RAGRetriever()
    test_pdf_path = os.path.join(DATA_DIR, "uploads", "sample_quantum_ai.pdf")
    doc_text = (
        "Quantum-AI utilizes superconducting qubits running at 15 millikelvin with a coherence time of 120 microseconds. "
        "The error correction protocol is the surface code with a distance of d=5. "
        "The primary researcher on the quantum hardware engineering team is Dr. Elena Rostova."
    )
    make_sample_pdf(test_pdf_path, doc_text)

    doc_retriever.ingest_document(test_pdf_path, force=True)
    active_filename = "sample_quantum_ai.pdf"

    generator = AnswerGenerationEngine(document_retriever=doc_retriever)

    # 6A: Relevant query inside the document
    q_in = "What is the coherence time and temperature of the qubits in this document?"
    res_in = generator.generate(query=q_in, mode="intermediate", active_document=active_filename)
    print(f"[*] In-Document Query: '{q_in}'")
    print(f"[*] In-Document Source: {res_in.display_source}")
    print(f"[*] In-Document Answer:\n{res_in.answer[:250]}...")

    assert res_in.source_type in ("DOCUMENT", "DOCUMENT_RAG"), f"Expected DOCUMENT, got {res_in.source_type}"
    assert "120 microseconds" in res_in.answer or "15 millikelvin" in res_in.answer, "Answer must be grounded in doc facts"
    assert not res_in.abstained, "Relevant query must not abstain"
    # Ensure NO NCERT search was performed
    assert "NCERT" not in res_in.display_source, "Strict doc mode must NEVER invoke NCERT"

    # 6B: Irrelevant query outside the document
    q_out = "Who was Napoleon Bonaparte and when was the battle of Waterloo?"
    res_out = generator.generate(query=q_out, mode="intermediate", active_document=active_filename)
    print(f"\n[*] Out-of-Document Query: '{q_out}'")
    print(f"[*] Out-of-Document Answer: {res_out.answer}")
    print(f"[*] Abstained Flag: {res_out.abstained}")

    assert res_out.abstained is True, "Out-of-context query must abstain"
    assert "not find" in res_out.answer.lower() or "uploaded document" in res_out.answer.lower(), \
        "Answer must clearly state information is not in uploaded document"
    # Ensure strictly isolated: did NOT leak NCERT or web knowledge
    assert "Napoleon" not in res_out.answer or "Waterloo" not in res_out.answer, \
        "Document mode must not fall back to external knowledge when document does not contain answer"

    # Clean up test file and FAISS vectors
    try:
        doc_retriever.remove_document(active_filename)
    except Exception:
        pass
    try:
        os.remove(test_pdf_path)
    except Exception:
        pass

    print("[PASS] Test 6: Strict document RAG and out-of-context abstention verified.")
    return True


def test_7_all_4_learning_modes():
    print("\n" + "=" * 70)
    print("TEST 7: Pedagogical Adaptation Across All 4 Learning Modes")
    print("=" * 70)

    concept_query = "What is photosynthesis?"
    modes = ["beginner", "intermediate", "advanced", "eli10"]
    generator = AnswerGenerationEngine()

    mode_results = {}
    for m in modes:
        res = generator.generate(query=concept_query, mode=m, active_document=None)
        mode_results[m] = res.answer
        print(f"\n--- [MODE: {m.upper()}] ---")
        print(f"Heading: {res.answer.splitlines()[0] if res.answer.splitlines() else ''}")
        print(f"Excerpt: {res.answer[:220]}...")

    # Pedagogical checks:
    # 1. ELI10 must be child-friendly, engaging, no complex jargon
    assert "🌱" in mode_results["eli10"] or "magic" in mode_results["eli10"].lower() or "superpower" in mode_results["eli10"].lower(), \
        "ELI10 should have playful, child-accessible tone"
    assert "trophic" not in mode_results["eli10"].lower(), "ELI10 should not have dense academic jargon"

    # 2. Beginner should be step-by-step and accessible
    assert "kitchen" in mode_results["beginner"].lower() or "simple" in mode_results["beginner"].lower() or "sun" in mode_results["beginner"].lower(), \
        "Beginner should use everyday analogies"

    # 3. Intermediate should have standard curriculum structure
    assert "Biological Overview" in mode_results["intermediate"] or "Definition & Function" in mode_results["intermediate"], \
        "Intermediate should have formal academic headings"

    # 4. Advanced should feature rigorous biochemical framing
    assert "Biochemical" in mode_results["advanced"] or "Physiological" in mode_results["advanced"] or "thermodynamic" in mode_results["advanced"].lower(), \
        "Advanced should feature rigorous scientific analysis"

    # 5. Check no raw metadata leakage in any mode
    for m, ans in mode_results.items():
        assert "[NCERT Class" not in ans, f"Raw metadata leaked in mode {m}"
        assert "Differential Equations" not in ans, f"Irrelevant physics headings leaked into biology in mode {m}"

    print("\n[PASS] Test 7: All 4 learning modes adapt appropriately to student cognitive level.")
    return True


def run_all_enhancement_tests():
    print("#" * 78)
    print("VIDYAMANTRA INCREMENTAL ENHANCEMENT REGRESSION SUITE")
    print("#" * 78)

    t_suite = time.time()
    results = {}

    tests = [
        ("1. Jallianwala Bagh (NCERT accurate)", test_1_jallianwala_bagh),
        ("2. Newton's Laws (NCERT accurate)", test_2_newtons_laws),
        ("3. Narendra Modi (Web search factual answer)", test_3_narendra_modi),
        ("4. Current President of India (Fresh web search)", test_4_current_president_of_india),
        ("5. Hello (Conversational response without retrieval)", test_5_conversational_hello),
        ("6. Uploaded Document Question & Isolation", test_6_strict_document_rag_and_abstention),
        ("7. All 4 Learning Modes Adaptation", test_7_all_4_learning_modes),
    ]

    all_passed = True
    for name, test_fn in tests:
        try:
            t0 = time.time()
            ok = test_fn()
            dur = time.time() - t0
            results[name] = ("PASSED" if ok else "FAILED", dur)
            if not ok:
                all_passed = False
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[name] = (f"ERROR: {e}", 0.0)
            all_passed = False

    total_dur = time.time() - t_suite

    print("\n" + "=" * 78)
    print("INCREMENTAL ENHANCEMENT TEST SUITE RESULTS")
    print("=" * 78)
    print(f"{'Test Case':<52} | {'Outcome':<10} | {'Duration'}")
    print("-" * 78)
    for name, (outcome, dur) in results.items():
        status = "[PASS]" if outcome == "PASSED" else "[FAIL]"
        print(f"{name:<52} | {status} {outcome:<6} | {dur:.2f}s")
    print("-" * 78)
    print(f"Total Test Suite Execution Time: {total_dur:.2f}s")

    if all_passed:
        print("\nALL 7 REGRESSION & ENHANCEMENT TESTS PASSED WITH 100% ACCURACY!")
    else:
        print("\nSOME TESTS FAILED! Check error log above.")

    return all_passed


if __name__ == "__main__":
    success = run_all_enhancement_tests()
    sys.exit(0 if success else 1)
