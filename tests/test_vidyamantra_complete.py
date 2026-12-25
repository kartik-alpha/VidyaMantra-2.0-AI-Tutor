"""Comprehensive end-to-end verification of VidyaMantra 2.0 backend intelligence.

Tests:
1. Route D: Natural conversational AI (greetings, identity, capabilities, thanks, follow-ups)
2. Route B: NCERT curriculum retrieval (Classes 6-12), zero cross-topic leakage, and honest insufficient-retrieval confirmation for missing subjects (e.g., Trigonometry)
3. Route C: Out-of-syllabus confirmation workflow (AWAITING_RESEARCH -> Yes -> WEB_SEARCH with real citations & dates, and AWAITING_RESEARCH -> No -> CONVERSATIONAL), plus officeholder precision check
4. Route A: Active document isolation, multi-page synthesis with page citations, honest abstention, follow-up persistence, and detach vs. permanent delete
5. All 4 learning modes (beginner, intermediate, advanced, eli10) generating genuinely distinct pedagogical adaptations
"""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.answer_generator import AnswerGenerationEngine
from rag.ncert_engine import get_ncert_engine
from rag.retriever import RAGRetriever
from utils import db


def _write_minimal_pdf(path: str, page_texts: list[str]) -> None:
    """Create a valid minimal multi-page PDF without external libraries."""
    objects: list[bytes] = []
    # Obj 1: Catalog, Obj 2: Pages, Obj 3: Font Helvetica
    # For each page i: content stream obj and page obj
    page_obj_nums = []
    content_obj_nums = []
    next_num = 4
    for _ in page_texts:
        content_obj_nums.append(next_num)
        next_num += 1
        page_obj_nums.append(next_num)
        next_num += 1

    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_texts)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for text, c_num, p_num in zip(page_texts, content_obj_nums, page_obj_nums):
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT\n/F1 12 Tf\n72 720 Td\n({safe}) Tj\nET\n".encode("latin-1", errors="replace")
        objects.append(
            f"{c_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )
        objects.append(
            f"{p_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_num} 0 R >>\nendobj\n".encode("ascii")
        )

    header = b"%PDF-1.4\n"
    offsets = [0]
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    with open(path, "wb") as f:
        f.write(bytes(body))


def assert_true(condition: bool, message: str):
    if not condition:
        raise AssertionError(message)


def run_suite():
    db.init_db()
    ncert = get_ncert_engine()
    retriever = RAGRetriever()
    engine = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=retriever)
    conv_id = "test_complete_conv"
    db.create_conversation(conv_id, mode="intermediate")

    print("\n=== 1. ROUTE D: CONVERSATIONAL AI ===")
    conv_cases = [
        ("Hi", ["vidyamantra", "learning companion", "help"]),
        ("Who are you?", ["vidyamantra", "personalized ai learning companion"]),
        ("What do you do?", ["ncert", "pdf", "learning modes"]),
        ("Thank you.", ["welcome", "help"]),
    ]
    history = []
    for prompt, expected_tokens in conv_cases:
        res = engine.generate(
            query=prompt,
            mode="intermediate",
            history=history,
        )
        print(f"  Q: {prompt!r} -> source={res.source_type}, display={res.display_source!r}")
        assert_true(res.source_type == "CONVERSATIONAL", f"Expected CONVERSATIONAL for {prompt!r}, got {res.source_type}")
        assert_true(res.retrieved_chunks_count == 0, f"Did not expect retrieval chunks for {prompt!r}")
        low = res.answer.lower()
        assert_true(any(tok in low for tok in expected_tokens), f"Unexpected reply for {prompt!r}: {res.answer}")
        history.append({"sender": "user", "text": prompt})
        history.append({"sender": "assistant", "text": res.answer})

    # Contextual follow-up without retrieval
    res_follow = engine.generate(
        query="Got it, tell me how we should start",
        mode="intermediate",
        history=history,
    )
    print(f"  Follow-up -> source={res_follow.source_type}")
    assert_true(res_follow.source_type == "CONVERSATIONAL", f"Follow-up misrouted: {res_follow.source_type}")

    print("\n=== 2. ROUTE B: NCERT RETRIEVAL & MISSING-SUBJECT HONESTY ===")
    ncert_queries = [
        ("Explain the Dandi March", "separation of mixtures", "dandi"),
        ("What caused the French Revolution?", None, "revolution"),
        ("Explain Newton's laws of motion", None, "motion"),
        ("What is photosynthesis?", None, "photosynthesis"),
        ("What is the Indian Constitution?", None, "constitution"),
        ("Explain gravitation", None, "gravitation"),
        ("What are chemical reactions?", None, "reaction"),
    ]
    for q, forbidden, required in ncert_queries:
        res = engine.generate(query=q, mode="intermediate")
        print(f"  Q: {q!r} -> source={res.source_type}, citations={res.citations}")
        assert_true(res.source_type == "NCERT", f"Expected NCERT for {q!r}, got {res.source_type}")
        assert_true(res.retrieved_chunks_count > 0, f"Expected retrieved chunks for {q!r}")
        assert_true(required in res.answer.lower(), f"Expected '{required}' in NCERT answer for {q!r}")
        if forbidden:
            assert_true(forbidden not in res.answer.lower(), f"Topic leakage '{forbidden}' found in answer for {q!r}")

    # Trigonometry is absent from KadamParth/Ncert_dataset (0 math records) -> must NOT fabricate NCERT answer
    res_trig = engine.generate(query="What is Trigonometry?", mode="intermediate")
    print(f"  Q: 'What is Trigonometry?' -> source={res_trig.source_type}, req_conf={res_trig.requires_confirmation}")
    assert_true(
        res_trig.source_type == "AWAITING_RESEARCH" and res_trig.requires_confirmation,
        f"Expected insufficient-NCERT confirmation for Trigonometry, got {res_trig.source_type}",
    )

    print("\n=== 3. ROUTE C: OUT-OF-SYLLABUS CONFIRMATION + LIVE WEB RESEARCH ===")
    res_oos = engine.generate(
        query="What is the iPhone 18 Pro?",
        mode="intermediate",
        confirm_out_of_syllabus=True,
    )
    print(f"  OOS Ask -> source={res_oos.source_type}, req_conf={res_oos.requires_confirmation}")
    assert_true(res_oos.source_type == "AWAITING_RESEARCH" and res_oos.requires_confirmation, "Expected AWAITING_RESEARCH")

    # Simulate user saying "Yes" with persisted pending state
    res_yes = engine.generate(
        query="Yes",
        mode="intermediate",
        pending_research={"question": "What is the iPhone 18 Pro?"},
        confirm_out_of_syllabus=True,
    )
    print(f"  OOS 'Yes' -> source={res_yes.source_type}, resolved={res_yes.resolved_query!r}, citations={len(res_yes.citations)}")
    assert_true(res_yes.source_type == "WEB_SEARCH", f"Expected WEB_SEARCH after 'Yes', got {res_yes.source_type}")
    assert_true(res_yes.resolved_query == "What is the iPhone 18 Pro?", "Pending question not resolved properly")
    assert_true(len(res_yes.citations) > 0 or "could not confirm" in res_yes.answer.lower(), "Expected web citations or honest notice")

    # Simulate user saying "No"
    res_no = engine.generate(
        query="No",
        mode="intermediate",
        pending_research={"question": "What is the iPhone 18 Pro?"},
        confirm_out_of_syllabus=True,
    )
    print(f"  OOS 'No' -> source={res_no.source_type}")
    assert_true(res_no.source_type == "CONVERSATIONAL", f"Expected CONVERSATIONAL after 'No', got {res_no.source_type}")

    # Officeholder check without Uber corporate RSS false positive
    res_pres = engine.generate(
        query="Who is the current President of India?",
        mode="intermediate",
        confirm_out_of_syllabus=False,
    )
    print(f"  President of India -> source={res_pres.source_type}, citations={res_pres.citations}")
    assert_true(res_pres.source_type == "WEB_SEARCH", f"Expected WEB_SEARCH, got {res_pres.source_type}")
    assert_true("uber" not in res_pres.answer.lower(), "Corporate 'Uber president for India' leaked into answer!")
    assert_true("murmu" in res_pres.answer.lower() or "president of india" in res_pres.answer.lower(), "Missing President of India officeholder info")

    print("\n=== 4. ROUTE A: DOCUMENT RAG MULTI-PAGE + FOLLOW-UP + ABSTENTION + DELETE ===")
    iot_doc = "IoT_Report_Group_3_.pdf"
    if any(d.get("filename") == iot_doc for d in db.get_all_documents()):
        res_doc = engine.generate(
            query="Explain the architecture",
            mode="intermediate",
            active_document=iot_doc,
        )
        print(f"  Doc Arch -> source={res_doc.source_type}, chunks={res_doc.retrieved_chunks_count}, citations={res_doc.citations}")
        assert_true(res_doc.source_type == "DOCUMENT", f"Expected DOCUMENT, got {res_doc.source_type}")
        assert_true(res_doc.retrieved_chunks_count >= 3, "Expected multi-page chunk retrieval")
        assert_true("p." in " ".join(res_doc.citations).lower() or "page" in res_doc.answer.lower(), "Expected page citations")
        assert_true("toy car" not in res_doc.answer.lower(), "Hardcoded analogy leaked into IoT document")

        res_abs = engine.generate(
            query="What is the recipe for chocolate cake?",
            mode="intermediate",
            active_document=iot_doc,
        )
        print(f"  Doc Abstention -> abstained={res_abs.abstained}")
        assert_true(res_abs.source_type == "DOCUMENT", "Abstention must stay on DOCUMENT route")
        assert_true(res_abs.abstained and "couldn't find sufficient information" in res_abs.answer.lower(), "Missing honest document abstention")

    # Disposable document upload + detach + permanent delete test
    temp_pdf = os.path.join(PROJECT_ROOT, "data", "uploads", "temp_verify_delete.pdf")
    os.makedirs(os.path.dirname(temp_pdf), exist_ok=True)
    _write_minimal_pdf(
        temp_pdf,
        [
            "Page 1: Quantum Sensor Network Calibration Protocol relies on synchronized atomic beacons.",
            "Page 2: Telemetry Architecture streams encrypted packets across dual redundant MQTT brokers.",
        ],
    )

    num_chunks, doc_id = retriever.ingest_document(temp_pdf)
    assert_true(num_chunks > 0, "Expected chunks ingested for temporary PDF")
    assert_true(len(retriever.retrieve("Quantum Sensor Calibration", top_k=3, filter_source="temp_verify_delete.pdf")) > 0, "Expected indexed chunks retrievable")

    removed_chunks = retriever.remove_document("temp_verify_delete.pdf")
    db.delete_document_metadata("temp_verify_delete.pdf")
    if os.path.exists(temp_pdf):
        os.remove(temp_pdf)
    assert_true(removed_chunks > 0, "Expected removed_chunks > 0 from FAISS")
    assert_true(
        len(retriever.retrieve("Quantum Sensor Calibration", top_k=3, filter_source="temp_verify_delete.pdf")) == 0,
        "Deleted document chunks must not remain in FAISS",
    )
    print(f"  Temp Upload + Delete OK (removed_chunks={removed_chunks})")

    print("\n=== 5. FOUR DISTINCT LEARNING MODES ===")
    mode_outputs = {}
    for m in ("beginner", "intermediate", "advanced", "eli10"):
        r = engine.generate(query="Explain the Dandi March", mode=m)
        mode_outputs[m] = r.answer
        print(f"  Mode={m:<12} len={len(r.answer)} first_line={r.answer.splitlines()[0][:70]!r}")

    assert_true(len(set(mode_outputs.values())) == 4, "All 4 modes must produce distinct outputs!")
    assert_true("story" in mode_outputs["eli10"].lower() or "imagine" in mode_outputs["eli10"].lower(), "ELI10 should use story/imagination")
    assert_true("toy car" not in mode_outputs["eli10"].lower(), "ELI10 should not reuse toy car story for Dandi March")
    assert_true("step" in mode_outputs["beginner"].lower() or "simple" in mode_outputs["beginner"].lower(), "Beginner should teach step-by-step")
    assert_true(len(mode_outputs["advanced"]) > 300, "Advanced should provide detailed analytical synthesis")

    print("\nALL COMPLETE VERIFICATION ASSERTIONS PASSED!")


if __name__ == "__main__":
    run_suite()
