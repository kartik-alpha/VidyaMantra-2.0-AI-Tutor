"""
=============================================================
VidyaMantra — tests/verify_live_endpoints.py
=============================================================
Starts the Flask server locally on port 5055, verifies all
REST endpoints, tests query execution, and shuts down cleanly.
=============================================================
"""

import sys
import time
import json
import threading
import urllib.request
from pathlib import Path

# Ensure UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import app

def run_server():
    app.run(host="127.0.0.1", port=5055, debug=False, threaded=True)

def main():
    print("=" * 65)
    print("  VIDYAMANTRA 2.0 — LIVE HTTP API ENDPOINT VERIFICATION")
    print("=" * 65)

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()
    time.sleep(2)

    base_url = "http://127.0.0.1:5055"

    # 1. /api/system/status
    req1 = urllib.request.urlopen(f"{base_url}/api/system/status")
    d1 = json.loads(req1.read().decode("utf-8"))
    assert d1.get("status") == "online", "System status should be online"
    assert d1.get("ncert_knowledge_base", {}).get("total_records") == 3500, "NCERT total records should be 3500"
    print(f"[OK] 1. GET /api/system/status -> Status: {d1.get('status')}, NCERT: {d1.get('ncert_knowledge_base', {}).get('total_records')} records")

    # 2. /api/stats
    req2 = urllib.request.urlopen(f"{base_url}/api/stats")
    d2 = json.loads(req2.read().decode("utf-8"))
    assert "total_chunks" in d2, "Stats should contain total_chunks"
    print(f"[OK] 2. GET /api/stats -> Total Chunks: {d2.get('total_chunks')}, Embedding: {d2.get('embedding_model')}")

    # 3. /api/documents
    req3 = urllib.request.urlopen(f"{base_url}/api/documents")
    d3 = json.loads(req3.read().decode("utf-8"))
    assert d3.get("status") == "success", "Documents status should be success"
    print(f"[OK] 3. GET /api/documents -> Registered Documents: {len(d3.get('documents', []))}")

    # 4. /api/query - NCERT Query (explicit NCERT session with no attached document)
    import uuid
    conv_id = f"verify_live_{uuid.uuid4().hex[:8]}"
    post_data = json.dumps({
        "question": "Explain the Dandi March.",
        "mode": "intermediate",
        "conversation_id": conv_id,
        "active_document": None,
    }).encode("utf-8")
    req4 = urllib.request.Request(f"{base_url}/api/query", data=post_data, headers={"Content-Type": "application/json"})
    d4 = json.loads(urllib.request.urlopen(req4).read().decode("utf-8"))
    assert d4.get("source_type") == "NCERT", "Source type must be NCERT"
    assert len(d4.get("citations", [])) > 0, "Citations must be non-empty"
    print(f"[OK] 4. POST /api/query (Dandi March) -> Source: {d4.get('source_type')}, Citations: {d4.get('citations')}")

    # 5. /api/query - Out-of-syllabus confirmation -> Web Search flow
    post_data_web = json.dumps({
        "question": "Who is the current President of India?",
        "mode": "beginner",
        "conversation_id": conv_id,
    }).encode("utf-8")
    req5a = urllib.request.Request(f"{base_url}/api/query", data=post_data_web, headers={"Content-Type": "application/json"})
    d5a = json.loads(urllib.request.urlopen(req5a).read().decode("utf-8"))
    assert d5a.get("source_type") == "AWAITING_RESEARCH", f"Expected AWAITING_RESEARCH, got {d5a.get('source_type')}"
    assert d5a.get("requires_confirmation") is True, "Expected requires_confirmation=True"

    post_data_yes = json.dumps({
        "question": "Yes",
        "mode": "beginner",
        "conversation_id": conv_id,
    }).encode("utf-8")
    req5b = urllib.request.Request(f"{base_url}/api/query", data=post_data_yes, headers={"Content-Type": "application/json"})
    d5 = json.loads(urllib.request.urlopen(req5b).read().decode("utf-8"))
    assert d5.get("source_type") == "WEB_SEARCH", f"Source type must be WEB_SEARCH, got {d5.get('source_type')}"
    assert "Murmu" in d5.get("response", ""), "Answer must contain current president Murmu"
    print(f"[OK] 5. POST /api/query (President of India -> Yes) -> Source: {d5.get('source_type')}, Verified: Droupadi Murmu")

    # 6. /api/query - Document Isolation Query
    doc_file = "Project_Synopsis__Fake_Currency_Detection_System_1.pdf"
    post_data_doc = json.dumps({
        "question": "What is the objective of the project?",
        "active_document": doc_file,
        "mode": "intermediate"
    }).encode("utf-8")
    req6 = urllib.request.Request(f"{base_url}/api/query", data=post_data_doc, headers={"Content-Type": "application/json"})
    d6 = json.loads(urllib.request.urlopen(req6).read().decode("utf-8"))
    assert d6.get("source_type") == "DOCUMENT", "Source type must be DOCUMENT"
    assert d6.get("hallucination", {}).get("grounded") is True, "Must be grounded"
    print(f"[OK] 6. POST /api/query (Active Doc) -> Source: {d6.get('source_type')}, Grounded: {d6.get('hallucination', {}).get('grounded')}")

    print("\nAll 6 Live HTTP Endpoints verified successfully! Service is fully operational.")

if __name__ == "__main__":
    main()
