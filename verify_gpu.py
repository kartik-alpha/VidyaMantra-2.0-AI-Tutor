"""End-to-end CUDA smoke check for VidyaMantra's LLM and embeddings."""
from __future__ import annotations

import time
import torch

from rag.embedder import get_embedder
from utils.model_loader import generate_response, load_model_with_adapter
from utils.prompt_builder import build_prompt


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA unavailable: torch={torch.__version__}, torch CUDA={torch.version.cuda}. "
            "Install the wheel from requirements-gpu.txt and check the NVIDIA driver."
        )

    device_name = torch.cuda.get_device_name(0)
    print(f"Torch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    print(f"GPU: {device_name}")

    # Exercise actual tensor allocation/kernel execution, not just device detection.
    probe = torch.randn((1024, 1024), device="cuda")
    _ = probe @ probe
    torch.cuda.synchronize()
    print(f"CUDA allocation: {torch.cuda.memory_allocated() / 2**20:.1f} MiB")
    del probe

    embedder = get_embedder()
    # Load and warm the model before timing so model initialization/download is
    # not incorrectly attributed to CUDA compute latency.
    embedder.model.encode(["GPU embedding warmup"], convert_to_numpy=True)
    torch.cuda.synchronize()
    corpus = [
        "Newton's second law relates force, mass, and acceleration.",
        "Plants use sunlight to convert carbon dioxide and water into sugars.",
    ] * 64
    cuda_start = time.perf_counter()
    cuda_vectors = embedder.embed_texts(corpus, batch_size=16, show_progress=False)
    torch.cuda.synchronize()
    cuda_seconds = time.perf_counter() - cuda_start
    print(f"Embedding: {cuda_vectors.shape}, device={embedder.model.device}, time={cuda_seconds:.3f}s")
    if str(embedder.model.device).split(":")[0] != "cuda":
        raise RuntimeError("SentenceTransformer did not execute on CUDA")

    # CPU comparison uses the same warmed embedding model and batch.
    embedder.model.to("cpu")
    embedder.device = "cpu"
    cpu_start = time.perf_counter()
    cpu_vectors = embedder.embed_texts(corpus, batch_size=16, show_progress=False)
    cpu_seconds = time.perf_counter() - cpu_start
    print(f"Embedding CPU comparison: {cpu_vectors.shape}, time={cpu_seconds:.3f}s")
    embedder.model.to("cuda")
    embedder.device = "cuda"

    model, tokenizer = load_model_with_adapter()
    model_device = next(model.parameters()).device
    print(f"LLM device: {model_device}; first parameter dtype: {next(model.parameters()).dtype}")
    if str(model_device).split(":")[0] != "cuda":
        raise RuntimeError(f"LLM did not load on CUDA (actual device: {model_device})")

    prompt = build_prompt(
        "Explain Newton's second law in one sentence.", mode="beginner"
    )
    torch.cuda.reset_peak_memory_stats()
    inference_start = time.perf_counter()
    answer, confidence = generate_response(
        model, tokenizer, prompt, max_new_tokens=48, do_sample=False
    )
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - inference_start
    if not answer.strip():
        raise RuntimeError("CUDA model produced an empty answer")

    print(f"LLM inference: device={next(model.parameters()).device}, time={inference_seconds:.3f}s")
    print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
    print(f"Confidence: {confidence:.3f}")
    print(f"Answer: {answer}")
    print("CUDA verification passed for tensor kernels, embeddings, and LLM inference.")


if __name__ == "__main__":
    main()
