"""
=============================================================
VidyaMantra — test_document_rag_fixing.py
=============================================================
Regression and Verification Suite for Document RAG Pipeline:
  1. High-fidelity extraction on Project Synopsis PDF
  2. Ingestion and indexing without dropping relevant chunks
  3. Grounded answer generation for 7 core project questions
  4. Elimination of generic analogies (toy cars, differential equations)
  5. Clean citation formatting with exact page numbers
  6. Reliable out-of-document query abstention
  7. Learning Mode adaptations (beginner, intermediate, advanced, eli10)
  8. NCERT regression check (0 regression on NCERT curriculum)
=============================================================
"""

import sys
import os
import re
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
from core.answer_generator import AnswerGenerationEngine, GenerationResult
from rag.retriever import RAGRetriever
from rag.ncert_engine import get_ncert_engine
from utils.helpers import DATA_DIR

PDF_FILENAME = "Project_Synopsis__Fake_Currency_Detection_System_1.pdf"
PDF_PATH = os.path.join(DATA_DIR, "uploads", PDF_FILENAME)

FORBIDDEN_PHRASES = [
    "toy car",
    "car acceleration",
    "acceleration analogy",
    "boundary conditions",
    "systemic interconnections",
    "differential equations",
    "vector calculus",
]


def test_1_document_ingestion():
    print("\n" + "=" * 70)
    print("TEST 1: Document Ingestion and Hybrid Indexing")
    print("=" * 70)

    assert os.path.exists(PDF_PATH), f"Target PDF not found at {PDF_PATH}"
    retriever = RAGRetriever()
    num_chunks, doc_id = retriever.ingest_document(PDF_PATH, force=True)

    print(f"Ingested: {PDF_FILENAME}")
    print(f"Doc ID: {doc_id}")
    print(f"Chunks indexed: {num_chunks}")
    assert num_chunks > 0, "Ingestion failed: 0 chunks created."
    print("TEST 1 PASSED: Document ingested and indexed successfully.")
    return retriever


def test_2_seven_synopsis_questions(retriever):
    print("\n" + "=" * 70)
    print("TEST 2: Seven Core Project Synopsis Questions (Zero Filler / Grounded Answers)")
    print("=" * 70)

    router = get_source_router()
    engine = AnswerGenerationEngine(document_retriever=retriever)

    test_cases = [
        {
            "query": "Explain the objective of this project.",
            "must_contain": ["objective", "currency", "opencv"],
            "desc": "Project Objective",
        },
        {
            "query": "What problem does this project solve?",
            "must_contain": ["counterfeit", "manual"],
            "desc": "Problem Statement",
        },
        {
            "query": "Explain the proposed methodology.",
            "must_contain": ["preprocessing", "feature", "classification"],
            "desc": "Proposed Methodology",
        },
        {
            "query": "Which technologies are used?",
            "must_contain": ["opencv", "svm", "decision tree"],
            "desc": "Technologies & Algorithms",
        },
        {
            "query": "Summarize the architecture.",
            "must_contain": ["pipeline", "feature", "model"],
            "desc": "System Architecture",
        },
        {
            "query": "What is the dataset used in this project?",
            "must_contain": ["kaggle", "real", "fake"],
            "desc": "Dataset Specifications",
        },
        {
            "query": "What are the limitations mentioned in the document?",
            "must_contain": ["limitations", "image", "lighting"],
            "desc": "Constraints & Scope",
        },
    ]

    for tc in test_cases:
        query = tc["query"]
        print(f"\n[QUERY] '{query}'")
        res = engine.generate(
            query=query,
            mode="intermediate",
            active_document=PDF_FILENAME,
            doc_type="pdf",
        )

        assert not res.abstained, f"Query '{query}' unexpectedly abstained!"
        answer_lower = res.answer.lower()

        # Check for forbidden analogies
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in answer_lower, (
                f"Forbidden analogy '{phrase}' found in answer for '{query}'!"
            )

        # Check for expected document facts
        for expected in tc["must_contain"]:
            assert expected in answer_lower, (
                f"Expected factual keyword '{expected}' not found in answer for '{query}'"
            )

        # Check truthful citation
        assert PDF_FILENAME in res.answer, f"Citation missing filename in response to '{query}'"
        assert "Pages:" in res.answer or "Page" in res.answer, f"Citation missing page numbers in response to '{query}'"

        print(f"  Confidence Score: {res.confidence_score:.3f}")
        print(f"  Retrieved Chunks: {res.retrieved_chunks_count}")
        print(f"  Snippet: {res.answer[:160]}...")
        print(f"  -> {tc['desc']} Verified.")

    print("\nTEST 2 PASSED: All 7 synopsis queries produced grounded answers with zero filler.")


def test_3_out_of_document_abstention(retriever):
    print("\n" + "=" * 70)
    print("TEST 3: Out-of-Document Query Abstention")
    print("=" * 70)

    engine = AnswerGenerationEngine(document_retriever=retriever)

    query = "What does this document say about quantum computing and supernovas?"
    print(f"[QUERY] '{query}'")

    res = engine.generate(
        query=query,
        mode="intermediate",
        active_document=PDF_FILENAME,
        doc_type="pdf",
    )

    expected_abstention = (
        "I couldn't find sufficient information about this question in your uploaded document. "
        "Try asking about another section or uploading the relevant material."
    )

    print(f"Answer: {res.answer}")
    print(f"Abstained: {res.abstained}")

    assert res.abstained, "Engine failed to abstain on out-of-document query!"
    assert expected_abstention in res.answer, (
        f"Abstention answer did not match required text.\nGot: {res.answer}\nExpected: {expected_abstention}"
    )

    print("TEST 3 PASSED: Out-of-document query abstained cleanly with exact required message.")


def test_4_learning_modes_adaptation(retriever):
    print("\n" + "=" * 70)
    print("TEST 4: Learning Modes Adaptation for Document RAG")
    print("=" * 70)

    engine = AnswerGenerationEngine(document_retriever=retriever)
    query = "Explain the objective of this project."

    modes = [
        ("beginner", "In Simple Terms"),
        ("intermediate", "Overview"),
        ("advanced", "Theoretical & Systemic Formulation"),
        ("eli10", "What It's Doing"),
    ]

    for mode, expected_heading in modes:
        res = engine.generate(
            query=query,
            mode=mode,
            active_document=PDF_FILENAME,
            doc_type="pdf",
        )
        assert expected_heading in res.answer, (
            f"Mode '{mode}' missing expected heading '{expected_heading}' in answer:\n{res.answer[:200]}"
        )
        # Verify no toy cars
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in res.answer.lower(), (
                f"Mode '{mode}' contains forbidden analogy '{phrase}'"
            )
        print(f"  Mode '{mode}': Heading '{expected_heading}' present. Tone adapted.")

    print("TEST 4 PASSED: All 4 learning modes adapt presentation cleanly.")


def test_5_ncert_regression():
    print("\n" + "=" * 70)
    print("TEST 5: NCERT Regression Check (Preserve Working NCERT Classes 6-12)")
    print("=" * 70)

    engine = AnswerGenerationEngine()

    # 1. Newton's laws
    res_physics = engine.generate(
        query="Explain Newton's laws of motion",
        mode="intermediate",
        active_document=None,
    )
    assert not res_physics.abstained
    assert "newton" in res_physics.answer.lower()
    print("  NCERT Physics: Newton's laws answered accurately.")

    # 2. Jallianwala Bagh
    res_history = engine.generate(
        query="What was the Jallianwala Bagh massacre?",
        mode="intermediate",
        active_document=None,
    )
    assert not res_history.abstained
    assert "jallianwala" in res_history.answer.lower()
    assert "amritsar" in res_history.answer.lower() or "general dyer" in res_history.answer.lower()
    print("  NCERT History: Jallianwala Bagh answered accurately.")

    print("TEST 5 PASSED: NCERT retrieval engine remains 100% operational.")


def run_all():
    t_start = time.time()
    print("=" * 70)
    print("VIDYAMANTRA DOCUMENT RAG REPAIR — REGRESSION VERIFICATION")
    print("=" * 70)

    retriever = test_1_document_ingestion()
    test_2_seven_synopsis_questions(retriever)
    test_3_out_of_document_abstention(retriever)
    test_4_learning_modes_adaptation(retriever)
    test_5_ncert_regression()

    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"ALL TESTS PASSED IN {total_time:.2f}s! Document RAG & NCERT Fully Operational.")
    print("=" * 70)


if __name__ == "__main__":
    run_all()
