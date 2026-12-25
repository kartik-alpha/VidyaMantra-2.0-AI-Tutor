"""
=============================================================
VidyaMantra — utils/helpers.py
=============================================================
Central utility module: logging, device detection, path
management, and miscellaneous helper functions.
=============================================================
"""

import os
import sys
import logging
import torch
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────────────────
#  Project-wide constants
# ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ADAPTER_DIR = MODELS_DIR / "vidyamantra_adapter"
FAISS_DIR = DATA_DIR / "faiss_index"

# Default model identifiers
BASE_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ──────────────────────────────────────────────────────────
#  Logging setup
# ──────────────────────────────────────────────────────────
def setup_logger(
    name: str = "vidyamantra",
    level: int = logging.INFO,
    log_file: str | None = None,
) -> logging.Logger:
    """
    Create and return a configured logger instance.

    Parameters
    ----------
    name : str
        Logger name (default "vidyamantra").
    level : int
        Logging level (default INFO).
    log_file : str or None
        If provided, logs are also written to this file.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)

    # Prevent duplicate handlers when called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional file handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Module-level default logger
logger = setup_logger()


# ──────────────────────────────────────────────────────────
#  Device detection
# ──────────────────────────────────────────────────────────
def get_device() -> torch.device:
    """
    Detect the best available compute device.

    Returns 'cuda' if NVIDIA GPU available, 'mps' for Apple
    Silicon, otherwise 'cpu'.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info(f"Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple MPS backend")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU (no GPU detected)")
    return device


def is_gpu_available() -> bool:
    """Check if CUDA GPU is available."""
    return torch.cuda.is_available()


# ──────────────────────────────────────────────────────────
#  Path utilities
# ──────────────────────────────────────────────────────────
def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist, return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def adapter_exists() -> bool:
    """Check if a fine-tuned PEFT adapter has been saved."""
    adapter_config = ADAPTER_DIR / "adapter_config.json"
    return adapter_config.exists()


# ──────────────────────────────────────────────────────────
#  Memory utilities
# ──────────────────────────────────────────────────────────
def print_gpu_memory() -> None:
    """Print current GPU memory usage (CUDA only)."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        logger.info(
            f"GPU Memory — Allocated: {allocated:.2f} GB | "
            f"Reserved: {reserved:.2f} GB"
        )


def clear_gpu_cache() -> None:
    """Free unused GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("GPU cache cleared")


# ──────────────────────────────────────────────────────────
#  Text utilities
# ──────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Basic text cleaning: collapse whitespace, strip leading
    and trailing whitespace.
    """
    import re
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def truncate(text: str, max_len: int = 500) -> str:
    """Truncate text to max_len characters with ellipsis."""
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


# ──────────────────────────────────────────────────────────
#  Timestamp helper
# ──────────────────────────────────────────────────────────
def timestamp_str() -> str:
    """Return current timestamp as a filename-safe string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
