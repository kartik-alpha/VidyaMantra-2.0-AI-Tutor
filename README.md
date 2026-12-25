# 📚 VidyaMantra: Personalized AI Learning Workspace

**Author:** Kartik  
**Fine-Tuned LLM + Dynamic PDF-based RAG**

> An educational AI workspace that combines QLoRA fine-tuned intelligence on the NCERT dataset with dynamic PDF-based Retrieval-Augmented Generation for personalized learning.

---

## 🏗️ Architecture

```
VidyaMantra/
├── app.py                    # Main entry point (Flask Web App + CLI router)
├── requirements.txt          # All dependencies
├── README.md                 # This file
│
├── templates/
│   └── index.html            # Premium Dashboard UI
│
├── data/                     # Data directory (FAISS index stored here)
├── models/                   # Fine-tuned adapter weights
│
├── training/                 # QLoRA Fine-Tuning Pipeline
│   ├── __init__.py
│   ├── train.py              # Full training script
│   ├── preprocess.py         # NCERT dataset preprocessing
│   └── qlora_config.py       # QLoRA/LoRA/BnB configuration
│
├── rag/                      # PDF-based RAG Pipeline
│   ├── __init__.py
│   ├── pdf_loader.py         # PDF text extraction
│   ├── chunker.py            # Recursive text chunking
│   ├── embedder.py           # Sentence-transformer embeddings
│   ├── vector_store.py       # FAISS vector database
│   └── retriever.py          # End-to-end retrieval
│
├── utils/                    # Shared Utilities
│   ├── __init__.py
│   ├── model_loader.py       # Model + adapter loading
│   ├── prompt_builder.py     # Learning mode prompts
│   └── helpers.py            # Logging, device detection
│
└── evaluation/               # Evaluation & Metrics
    ├── __init__.py
    ├── metrics.py             # BLEU, ROUGE-L, F1, hallucination
    └── compare_models.py     # Model comparison tables
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd vidhyamantra
pip install -r requirements.txt
```

### 2. Run the Web Application (Default)
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000` to access the personalized workspace.

### 3. Run with CLI Guided Setup
```bash
python app.py --guided
```

### 4. Run CLI Chatbot Mode
```bash
python app.py --cli
```

### 5. Fine-Tune on NCERT Dataset
```bash
python -m training.train                    # Full training
python -m training.train --max_samples 500  # Quick test
python -m training.train --epochs 5         # Custom epochs
```

### 6. Run Evaluation Benchmarks
```bash
# Via Web Dashboard UI (Evaluation tab)
# or via CLI:
python app.py --eval
# or
python -m evaluation.compare_models
```

## 🎓 Learning Modes

| Mode | Description |
|------|-------------|
| 🟢 **Beginner** | Simple language, step-by-step explanations, real-world analogies |
| 🟡 **Intermediate** | Standard academic vocabulary, structured answers with examples |
| 🔴 **Advanced** | Technical terminology, rigorous explanations, mathematical formulations |
| 🧒 **ELI10** | Super-simple explanations as if talking to a 10-year-old |

## 📄 PDF-based RAG

Upload any PDF document and the system will:
1. **Extract** text using pdfplumber
2. **Chunk** into overlapping segments (500 chars, 100 overlap)
3. **Embed** using sentence-transformers (all-MiniLM-L6-v2)
4. **Store** vectors in FAISS for fast retrieval
5. **Retrieve** relevant chunks during inference
6. **Inject** context into the prompt (model weights remain unchanged)

## 🔧 Tech Stack

- **Model**: TinyLlama-1.1B-Chat (QLoRA fine-tuned)
- **Quantization**: BitsAndBytes NF4 4-bit
- **Fine-Tuning**: PEFT + LoRA + QLoRA
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector DB**: FAISS (IndexFlatIP with cosine similarity)
- **PDF Processing**: pdfplumber + pypdf
- **Evaluation**: BLEU, ROUGE-L, F1, Hallucination Detection

## 📊 Evaluation Metrics

The project evaluates three model configurations:
1. **Base Model** — vanilla TinyLlama without fine-tuning
2. **Fine-Tuned Model** — QLoRA fine-tuned on NCERT dataset
3. **Fine-Tuned + RAG** — Fine-tuned model with PDF context retrieval

Metrics computed: BLEU, ROUGE-L (precision/recall/F1), Token F1, Hallucination Risk

## ⚙️ Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| GPU VRAM | 4 GB (4-bit) | 8 GB |
| Storage | 5 GB | 10 GB |
| CPU-only | Supported (slower) | — |

## 📝 License

This project is for educational purposes. MIT License.

### NVIDIA CUDA on Windows

For Python 3.13 on Windows with a supported NVIDIA GPU, install the CUDA-enabled PyTorch wheel using `python -m pip install -r requirements-gpu.txt`, then install the remaining project packages with `python -m pip install -r requirements.txt`. The application checks `torch.cuda.is_available()` at runtime, uses 4-bit NF4 model loading when CUDA and bitsandbytes support it, and uses CUDA sentence-transformer embeddings when available. CPU remains the fallback. Verify the active device in **System Diagnostics** or with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"`.

FAISS remains CPU-based: this project uses small 384-dimensional indexes where CPU search avoids GPU transfer overhead, and the standard Windows package in this environment is `faiss-cpu`.

For CUDA 12.4 drivers (e.g., driver 552.x on GTX 1650 with Python 3.11), use the CUDA 12.4 PyTorch wheel index (`https://download.pytorch.org/whl/cu124`) inside a dedicated virtual environment if you want GPU acceleration without touching global Python packages.
