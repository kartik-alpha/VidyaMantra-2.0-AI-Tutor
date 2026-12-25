"""
=============================================================
VidyaMantra — utils/model_loader.py
=============================================================
Model loading pipeline with automatic detection of:
  • GPU / CPU availability
  • 4-bit quantization support (bitsandbytes)
  • PEFT adapter presence

Loads the base TinyLlama model and, if available, merges
the fine-tuned QLoRA adapter on top.
=============================================================
"""

from __future__ import annotations

import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from utils.helpers import (
    logger,
    get_device,
    is_gpu_available,
    adapter_exists,
    BASE_MODEL_NAME,
    ADAPTER_DIR,
    print_gpu_memory,
)

# ──────────────────────────────────────────────────────────
#  Quantization config builder
# ──────────────────────────────────────────────────────────
def _build_bnb_config() -> BitsAndBytesConfig | None:
    """
    Build a 4-bit quantization config for bitsandbytes.

    Returns None if CUDA is not available (BnB requires GPU).
    """
    if not is_gpu_available():
        logger.warning(
            "No CUDA GPU detected — skipping 4-bit quantization. "
            "Model will load in bfloat16/low-memory mode on CPU (slower but uses ~2× less RAM than float32)."
        )
        return None

    try:
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        logger.info("4-bit quantization config created (NF4 + double quant)")
        return config
    except Exception as e:
        logger.warning(f"Could not create BnB config: {e}. Loading without quantization.")
        return None


# ──────────────────────────────────────────────────────────
#  Tokenizer loader
# ──────────────────────────────────────────────────────────
def load_tokenizer(model_name: str = BASE_MODEL_NAME) -> AutoTokenizer:
    """
    Load and configure the tokenizer.

    Sets padding token to EOS if not already defined, and
    configures left-padding for generation.
    """
    logger.info(f"Loading tokenizer: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    # Ensure padding token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Use left padding for generation (decoder-only models)
    tokenizer.padding_side = "left"

    logger.info(
        f"Tokenizer loaded — vocab size: {tokenizer.vocab_size}, "
        f"pad_token: '{tokenizer.pad_token}'"
    )
    return tokenizer


# ──────────────────────────────────────────────────────────
#  Base model loader
# ──────────────────────────────────────────────────────────
def load_base_model(
    model_name: str = BASE_MODEL_NAME,
    quantize: bool = True,
) -> AutoModelForCausalLM:
    """
    Load the base causal language model.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
    quantize : bool
        Whether to attempt 4-bit quantization (requires GPU).

    Returns
    -------
    AutoModelForCausalLM
    """
    logger.info(f"Loading base model: {model_name}")

    bnb_config = _build_bnb_config() if quantize else None

    kwargs = {
        "pretrained_model_name_or_path": model_name,
        "trust_remote_code": True,
    }

    if bnb_config is not None:
        kwargs["quantization_config"] = bnb_config
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        # Keep acceleration enabled even if bitsandbytes is absent or fails to
        # initialize; an FP16 TinyLlama fits this class of GPU in many setups.
        kwargs["dtype"] = torch.float16
        kwargs["device_map"] = {"": 0}
        kwargs["low_cpu_mem_usage"] = True
    else:
        # CPU fallback — load in bfloat16 with low_cpu_mem_usage to avoid ~4.4 GB FP32 peak RAM
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = "cpu"
        kwargs["low_cpu_mem_usage"] = True

    try:
        model = AutoModelForCausalLM.from_pretrained(**kwargs)
        logger.info("Base model loaded successfully")
        print_gpu_memory()
        return model
    except Exception as e:
        if torch.cuda.is_available():
            import gc
            if bnb_config is not None:
                logger.warning(f"4-bit CUDA model load failed ({e}); retrying FP16 directly on CUDA")
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name, trust_remote_code=True, dtype=torch.float16,
                        device_map={"": 0}, low_cpu_mem_usage=True,
                    )
                    logger.info("Base model loaded on CUDA in FP16 (4-bit quantization unavailable)")
                    print_gpu_memory()
                    return model
                except Exception as cuda_error:
                    logger.warning(f"CUDA FP16 fallback also failed ({cuda_error}); falling back to CPU bfloat16")
                    e = cuda_error
            gc.collect()
            torch.cuda.empty_cache()
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, trust_remote_code=True, dtype=torch.bfloat16,
                    device_map="cpu", low_cpu_mem_usage=True,
                )
                logger.warning("Base model loaded on CPU after CUDA loading failures")
                return model
            except Exception as cpu_error:
                logger.error(f"CPU fallback failed too: {cpu_error}")
                raise
        logger.error(f"Failed to load model: {e}")
        raise


# ──────────────────────────────────────────────────────────
#  PEFT adapter loader
# ──────────────────────────────────────────────────────────
def load_model_with_adapter(
    model_name: str = BASE_MODEL_NAME,
    adapter_path: str | Path = ADAPTER_DIR,
    quantize: bool = True,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load base model and merge the QLoRA PEFT adapter if available.

    Parameters
    ----------
    model_name : str
        Base model identifier.
    adapter_path : str or Path
        Path to the saved PEFT adapter directory.
    quantize : bool
        Whether to use 4-bit quantization.

    Returns
    -------
    tuple[model, tokenizer]
    """
    tokenizer = load_tokenizer(model_name)
    model = load_base_model(model_name, quantize=quantize)

    adapter_path = Path(adapter_path)

    if adapter_path.exists() and (adapter_path / "adapter_config.json").exists():
        try:
            from peft import PeftModel

            logger.info(f"Loading PEFT adapter from: {adapter_path}")
            model = PeftModel.from_pretrained(model, str(adapter_path))
            logger.info("PEFT adapter merged successfully ✓")
        except ImportError:
            logger.warning("peft not installed — using base model only")
        except Exception as e:
            logger.warning(f"Could not load adapter: {e} — using base model")
    else:
        logger.info(
            "No fine-tuned adapter found — using base model. "
            "Run 'python -m training.train' to fine-tune."
        )

    return model, tokenizer


# ──────────────────────────────────────────────────────────
#  Inference helper
# ──────────────────────────────────────────────────────────
def generate_response(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.15,
    do_sample: bool | None = None,
    seed: int | None = None,
    return_meta: bool = False,
) -> tuple[str, float] | tuple[str, float, dict]:
    """
    Generate a response from the model given a formatted prompt.

    Parameters
    ----------
    model : AutoModelForCausalLM
    tokenizer : AutoTokenizer
    prompt : str
        Fully formatted prompt (from prompt_builder).
    max_new_tokens : int
    temperature : float
        Sampling temperature (0.0 to 1.5). If 0.0, greedy decoding is used.
    top_p : float
        Nucleus sampling threshold.
    top_k : int
        Top-k sampling threshold.
    repetition_penalty : float
    do_sample : bool or None
        If None, automatically set to False when temperature <= 1e-4, else True.
    seed : int or None
        Random seed for reproducibility.
    return_meta : bool
        If True, returns (response, confidence, generation_metadata).

    Returns
    -------
    tuple[str, float] or tuple[str, float, dict]
        (generated_text, confidence_score) or with metadata dict.
    """
    device = next(model.parameters()).device

    # Set seed if specified; otherwise record the active seed
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        actual_seed = seed
    else:
        actual_seed = int(torch.initial_seed() % (2**31 - 1))

    # Determine mathematically valid decoding strategy
    if do_sample is None:
        do_sample = bool(temperature > 1e-4)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "do_sample": do_sample,
        "output_scores": True,
        "return_dict_in_generate": True,
    }

    if do_sample:
        gen_kwargs["temperature"] = max(0.01, float(temperature))
        gen_kwargs["top_p"] = min(1.0, max(0.01, float(top_p)))
        if top_k and int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
    # Note: When do_sample=False, temperature/top_p/top_k have no mathematical meaning
    # and passing them causes warnings or crashes in Transformers.

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **gen_kwargs,
        )

    # ── Decode generated tokens (skip input tokens) ──
    generated_ids = outputs.sequences[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    # ── Compute confidence score from generation scores ──
    confidence = _compute_confidence(outputs.scores)

    meta = {
        "temperature": float(temperature),
        "do_sample": do_sample,
        "top_p": float(top_p) if do_sample else None,
        "top_k": int(top_k) if do_sample else None,
        "repetition_penalty": float(repetition_penalty),
        "max_new_tokens": max_new_tokens,
        "seed": actual_seed,
    }

    if return_meta:
        return response, confidence, meta
    return response, confidence


def _compute_confidence(scores: tuple) -> float:
    """
    Compute an average confidence score from generation logits.

    Takes the softmax probabilities of the selected tokens and
    returns their geometric mean as a 0-1 confidence value.
    """
    if not scores:
        return 0.0

    import torch.nn.functional as F

    probs_list = []
    for step_scores in scores:
        # step_scores shape: (batch_size, vocab_size)
        probs = F.softmax(step_scores[0], dim=-1)
        max_prob = probs.max().item()
        probs_list.append(max_prob)

    if not probs_list:
        return 0.0

    # Geometric mean of per-token max probabilities
    import math
    log_sum = sum(math.log(p + 1e-10) for p in probs_list)
    confidence = math.exp(log_sum / len(probs_list))

    return round(min(confidence, 1.0), 4)


def generate_response_stream(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.15,
    do_sample: bool | None = None,
    seed: int | None = None,
    meta_container: dict | None = None,
):
    """
    Generate a response from the model as a stream of tokens, yielding (token, confidence_or_none).
    Populates meta_container['meta'] with generation parameters if provided.
    """
    from transformers import TextIteratorStreamer
    from threading import Thread

    device = next(model.parameters()).device

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        actual_seed = seed
    else:
        actual_seed = int(torch.initial_seed() % (2**31 - 1))

    if do_sample is None:
        do_sample = bool(temperature > 1e-4)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "do_sample": do_sample,
        "output_scores": True,
        "return_dict_in_generate": True,
    }

    if do_sample:
        gen_kwargs["temperature"] = max(0.01, float(temperature))
        gen_kwargs["top_p"] = min(1.0, max(0.01, float(top_p)))
        if top_k and int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)

    if meta_container is not None:
        meta_container["meta"] = {
            "temperature": float(temperature),
            "do_sample": do_sample,
            "top_p": float(top_p) if do_sample else None,
            "top_k": int(top_k) if do_sample else None,
            "repetition_penalty": float(repetition_penalty),
            "max_new_tokens": max_new_tokens,
            "seed": actual_seed,
        }

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
    ).to(device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    result_container = []

    def generate_task():
        try:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    streamer=streamer,
                    **gen_kwargs,
                )
                result_container.append(outputs)
        except Exception as e:
            logger.error(f"Error in generation thread: {e}")
        finally:
            streamer.end()

    thread = Thread(target=generate_task)
    thread.start()

    for new_text in streamer:
        yield new_text, None

    thread.join()

    confidence = 0.75
    if result_container:
        outputs = result_container[0]
        if hasattr(outputs, "scores") and outputs.scores:
            confidence = _compute_confidence(outputs.scores)

    yield "", confidence
