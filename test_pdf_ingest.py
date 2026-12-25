import sys
import os
import traceback
from pathlib import Path

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.helpers import logger
from rag.retriever import RAGRetriever

def make_sample_pdf(text: str) -> bytes:
    stream_content = f"BT\n/F1 12 Tf\n72 700 Td\n({text}) Tj\nET"
    return f"""%PDF-1.4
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

def test_ingest():
    pdf_path = os.path.join("data", "uploads", "sample_ncert_gravitation.pdf")
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    
    if not os.path.exists(pdf_path):
        physics_text = (
            "Universal Law of Gravitation: Every object in the universe attracts every other object "
            "with a force proportional to the product of their masses and inversely proportional "
            "to the square of the distance between them. The formula is F = G * m1 * m2 / r^2, "
            "where G is the universal gravitational constant."
        )
        with open(pdf_path, "wb") as f:
            f.write(make_sample_pdf(physics_text))
        print(f"Created sample NCERT PDF at: {pdf_path}")

    print(f"Testing ingestion of: {pdf_path}")
    
    try:
        retriever = RAGRetriever()
        print("RAGRetriever initialized.")
        
        # Test pdf_loader directly
        from rag.pdf_loader import load_pdf
        print("Extracting text from PDF...")
        text = load_pdf(pdf_path)
        print(f"Success! Extracted {len(text)} characters.")
        print("Sample text (first 200 chars):", repr(text[:200]))
        
        # Test chunker directly
        from rag.chunker import chunk_document
        print("Chunking text...")
        chunks = chunk_document(text, source=Path(pdf_path).name, chunk_size=500, chunk_overlap=100)
        print(f"Success! Created {len(chunks)} chunks.")
        
        if chunks:
            print("Sample chunk (first chunk):", repr(chunks[0]))
            
        # Test embedding and storing via retriever
        print("Ingesting via retriever...")
        retriever.clear()
        num_chunks = retriever.ingest_pdf(pdf_path, force=True)
        print(f"Success! Ingested {num_chunks} chunks.")
        
        print("Checking store size:", retriever.vector_store.size if retriever.vector_store else 0)
        
        # Test retrieval with relevant query
        print("\nTesting relevant query retrieval:")
        results = retriever.retrieve("What is the formula for gravitational force?", top_k=2)
        print(f"Retrieved {len(results)} chunks:")
        for r in results:
            print(f"- [Score: {r.score:.4f}] {r.text[:80]}...")
            
    except Exception as e:
        print("Error during ingestion pipeline:")
        traceback.print_exc()

if __name__ == "__main__":
    test_ingest()
