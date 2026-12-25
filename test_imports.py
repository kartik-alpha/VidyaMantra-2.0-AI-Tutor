import sys
import traceback

def test_imports():
    print("Testing backend dependencies and imports...")
    try:
        import torch
        print("torch version:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
    except Exception as e:
        print("torch import failed:")
        traceback.print_exc()

    try:
        import transformers
        print("transformers version:", transformers.__version__)
    except Exception as e:
        print("transformers import failed:")
        traceback.print_exc()

    try:
        import peft
        print("peft version:", peft.__version__)
    except Exception as e:
        print("peft import failed:")
        traceback.print_exc()

    try:
        import bitsandbytes
        print("bitsandbytes imported")
    except Exception as e:
        print("bitsandbytes import failed:")
        traceback.print_exc()

    try:
        import sentence_transformers
        print("sentence_transformers version:", sentence_transformers.__version__)
    except Exception as e:
        print("sentence_transformers import failed:")
        traceback.print_exc()

    try:
        import faiss
        print("faiss version:", faiss.__version__)
    except Exception as e:
        print("faiss import failed:")
        traceback.print_exc()

    try:
        import pdfplumber
        print("pdfplumber version:", pdfplumber.__version__)
    except Exception as e:
        print("pdfplumber import failed:")
        traceback.print_exc()

    try:
        import pypdf
        print("pypdf version:", pypdf.__version__)
    except Exception as e:
        print("pypdf import failed:")
        traceback.print_exc()

    try:
        import datasets
        print("datasets version:", datasets.__version__)
    except Exception as e:
        print("datasets import failed:")
        traceback.print_exc()

if __name__ == "__main__":
    test_imports()
