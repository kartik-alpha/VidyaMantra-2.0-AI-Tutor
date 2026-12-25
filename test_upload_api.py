import os
import sys
import io

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app
from utils.db import init_db

def run_test():
    print("Initializing database and Flask test client...")
    init_db()
    client = app.test_client()

    print("\n--- 1. Testing GET /api/stats ---")
    r_stats = client.get("/api/stats")
    print(f"Stats status: {r_stats.status_code}")
    print(f"Stats data: {r_stats.get_json()}")
    assert r_stats.status_code == 200

    print("\n--- 2. Testing PDF Upload to /api/upload ---")
    pdf_path = os.path.join("data", "uploads", "sample_ncert_gravitation.pdf")
    if not os.path.exists(pdf_path):
        from test_pdf_ingest import make_sample_pdf
        sample_text = (
            "Universal Law of Gravitation: Every object in the universe attracts every other object "
            "with a force proportional to the product of their masses and inversely proportional "
            "to the square of the distance between them. The formula is F = G * m1 * m2 / r^2."
        )
        os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
        with open(pdf_path, "wb") as f:
            f.write(make_sample_pdf(sample_text))

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    data = {
        "file": (io.BytesIO(pdf_bytes), "sample_ncert_gravitation.pdf")
    }
    r_upload = client.post("/api/upload", data=data, content_type="multipart/form-data")
    print(f"Upload status: {r_upload.status_code}")
    print(f"Upload response: {r_upload.get_json()}")
    assert r_upload.status_code == 200

    print("\n--- 3. Testing GET /api/documents ---")
    r_docs = client.get("/api/documents")
    print(f"Documents status: {r_docs.status_code}")
    print(f"Documents: {r_docs.get_json()}")
    assert r_docs.status_code == 200

    print("\nAll upload API tests passed successfully!")

if __name__ == "__main__":
    run_test()
