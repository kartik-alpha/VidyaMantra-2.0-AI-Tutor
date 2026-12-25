"""
=============================================================
VidyaMantra — config/generation_config.py
=============================================================
Central generation and decoding configuration for VidyaMantra.
Edit these parameters directly in VS Code to modify model inference.

Normal students do not see temperature sliders in the UI; all
inference queries read from this configuration file.
=============================================================
"""

import importlib
import logging

# =============================================================
#  EDITABLE GENERATION PARAMETERS
# =============================================================
TEMPERATURE: float = 0.7
TOP_P: float = 0.9
TOP_K: int = 50
REPETITION_PENALTY: float = 1.1
MAX_NEW_TOKENS: int = 512
DO_SAMPLE: bool = True
RANDOM_SEED: int = 42

# General knowledge fallback toggle:
# When False: if NCERT or Document has no answers, the system abstains.
# When True: general LLM knowledge is used only if clearly labeled as such.
ALLOW_GENERAL_KNOWLEDGE_FALLBACK: bool = False

# RAG Relevance threshold: chunks with cosine similarity below this are discarded
RAG_RELEVANCE_THRESHOLD: float = 0.30


def validate_generation_config(config_dict: dict | None = None) -> dict:
    """
    Validate that configuration values are within mathematically and technically sound ranges.
    Returns the validated configuration dictionary.
    """
    if config_dict is None:
        config_dict = get_generation_config(reload=False)

    temp = float(config_dict.get("temperature", TEMPERATURE))
    top_p = float(config_dict.get("top_p", TOP_P))
    top_k = int(config_dict.get("top_k", TOP_K))
    rep_penalty = float(config_dict.get("repetition_penalty", REPETITION_PENALTY))
    max_tokens = int(config_dict.get("max_new_tokens", MAX_NEW_TOKENS))
    do_sample = bool(config_dict.get("do_sample", DO_SAMPLE))
    seed = int(config_dict.get("random_seed", RANDOM_SEED))

    # Boundary checks
    if temp < 0.0 or temp > 2.0:
        raise ValueError(f"TEMPERATURE must be in range [0.0, 2.0], got {temp}")
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError(f"TOP_P must be in range (0.0, 1.0], got {top_p}")
    if top_k < 1:
        raise ValueError(f"TOP_K must be >= 1, got {top_k}")
    if rep_penalty < 1.0 or rep_penalty > 2.0:
        raise ValueError(f"REPETITION_PENALTY must be in range [1.0, 2.0], got {rep_penalty}")
    if max_tokens < 16 or max_tokens > 2048:
        raise ValueError(f"MAX_NEW_TOKENS must be in range [16, 2048], got {max_tokens}")

    # Mathematical consistency: if temperature <= 1e-4, sampling must be disabled (greedy)
    effective_do_sample = do_sample and (temp > 1e-4)

    return {
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": rep_penalty,
        "max_new_tokens": max_tokens,
        "do_sample": effective_do_sample,
        "random_seed": seed,
        "allow_general_fallback": bool(config_dict.get("allow_general_fallback", ALLOW_GENERAL_KNOWLEDGE_FALLBACK)),
        "relevance_threshold": float(config_dict.get("relevance_threshold", RAG_RELEVANCE_THRESHOLD)),
    }


def set_generation_parameter(key: str, value) -> dict:
    """
    Programmatically override a configuration hyperparameter in memory.
    """
    global TEMPERATURE, TOP_P, TOP_K, REPETITION_PENALTY, MAX_NEW_TOKENS, DO_SAMPLE, RANDOM_SEED, ALLOW_GENERAL_KNOWLEDGE_FALLBACK, RAG_RELEVANCE_THRESHOLD
    k = key.lower().strip()
    if k in ("temperature", "temp"):
        TEMPERATURE = float(value)
    elif k in ("top_p", "topp"):
        TOP_P = float(value)
    elif k in ("top_k", "topk"):
        TOP_K = int(value)
    elif k in ("repetition_penalty", "rep_penalty"):
        REPETITION_PENALTY = float(value)
    elif k in ("max_new_tokens", "max_tokens"):
        MAX_NEW_TOKENS = int(value)
    elif k in ("do_sample", "sample"):
        DO_SAMPLE = bool(value)
    elif k in ("random_seed", "seed"):
        RANDOM_SEED = int(value)
    elif k in ("allow_general_knowledge_fallback", "allow_general_fallback"):
        ALLOW_GENERAL_KNOWLEDGE_FALLBACK = bool(value)
    elif k in ("rag_relevance_threshold", "relevance_threshold"):
        RAG_RELEVANCE_THRESHOLD = float(value)
    return get_generation_config(reload=False)


def get_generation_config(reload: bool = False) -> dict:
    """
    Fetch the active generation parameters.
    If reload=True, re-reads this module from disk so edits take effect immediately.
    """
    global TEMPERATURE, TOP_P, TOP_K, REPETITION_PENALTY, MAX_NEW_TOKENS, DO_SAMPLE, RANDOM_SEED, ALLOW_GENERAL_KNOWLEDGE_FALLBACK, RAG_RELEVANCE_THRESHOLD

    if reload:
        try:
            import config.generation_config as self_mod
            importlib.reload(self_mod)
            TEMPERATURE = self_mod.TEMPERATURE
            TOP_P = self_mod.TOP_P
            TOP_K = self_mod.TOP_K
            REPETITION_PENALTY = self_mod.REPETITION_PENALTY
            MAX_NEW_TOKENS = self_mod.MAX_NEW_TOKENS
            DO_SAMPLE = self_mod.DO_SAMPLE
            RANDOM_SEED = self_mod.RANDOM_SEED
            ALLOW_GENERAL_KNOWLEDGE_FALLBACK = getattr(self_mod, "ALLOW_GENERAL_KNOWLEDGE_FALLBACK", False)
            RAG_RELEVANCE_THRESHOLD = getattr(self_mod, "RAG_RELEVANCE_THRESHOLD", 0.30)
        except Exception as e:
            logging.getLogger("vidyamantra").warning(f"Failed to reload generation_config: {e}")

    effective_do_sample = DO_SAMPLE and (TEMPERATURE > 1e-4)

    return {
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "repetition_penalty": REPETITION_PENALTY,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": effective_do_sample,
        "random_seed": RANDOM_SEED,
        "allow_general_fallback": ALLOW_GENERAL_KNOWLEDGE_FALLBACK,
        "relevance_threshold": RAG_RELEVANCE_THRESHOLD,
    }


# Validate at module load time
validate_generation_config(get_generation_config(reload=False))
