"""
=============================================================
VidyaMantra — training/qlora_config.py
=============================================================
QLoRA configuration: BitsAndBytes 4-bit quantization +
LoRA (Low-Rank Adaptation) hyperparameters + training args.

All configs are centralized here for easy tuning.
=============================================================
"""

from __future__ import annotations

import torch
from transformers import TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, TaskType

from utils.helpers import ADAPTER_DIR, is_gpu_available, logger


# ──────────────────────────────────────────────────────────
#  BitsAndBytes 4-bit Quantization Config
# ──────────────────────────────────────────────────────────
def get_bnb_config() -> BitsAndBytesConfig | None:
    """
    Return a BitsAndBytesConfig for 4-bit NF4 quantization.

    NF4 (Normal Float 4-bit) is the optimal quantization type
    for QLoRA. Double quantization further reduces memory.

    Returns None if CUDA is unavailable.
    """
    if not is_gpu_available():
        logger.warning("CUDA not available — cannot use 4-bit quantization for training")
        return None

    config = BitsAndBytesConfig(
        # ── Core 4-bit settings ──
        load_in_4bit=True,                     # Enable 4-bit loading
        bnb_4bit_quant_type="nf4",             # NF4 quantization type
        bnb_4bit_compute_dtype=torch.float16,  # Compute in FP16 for speed
        bnb_4bit_use_double_quant=True,        # Nested quantization saves ~0.4 bits/param
    )
    logger.info("BitsAndBytes 4-bit NF4 config created")
    return config


# ──────────────────────────────────────────────────────────
#  LoRA Configuration
# ──────────────────────────────────────────────────────────
def get_lora_config() -> LoraConfig:
    """
    Return a LoRA configuration for parameter-efficient fine-tuning.

    Key hyperparameters:
      r (rank): Controls capacity of adaptation. Higher = more
                parameters but more expressive. 16 is a good default.
      lora_alpha: Scaling factor. Typically set to 2 × r.
      lora_dropout: Regularization to prevent overfitting.
      target_modules: Which linear layers to apply LoRA to.
    """
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,                       # LoRA rank (decomposition rank)
        lora_alpha=32,              # LoRA scaling factor
        lora_dropout=0.05,          # Dropout for regularization
        bias="none",                # Don't train bias terms
        target_modules=[            # Apply LoRA to these modules
            "q_proj",               # Query projection
            "k_proj",               # Key projection
            "v_proj",               # Value projection
            "o_proj",               # Output projection
            "gate_proj",            # MLP gate
            "up_proj",              # MLP up projection
            "down_proj",            # MLP down projection
        ],
    )
    logger.info(
        f"LoRA config created — rank={config.r}, alpha={config.lora_alpha}, "
        f"targets={config.target_modules}"
    )
    return config


# ──────────────────────────────────────────────────────────
#  Training Arguments
# ──────────────────────────────────────────────────────────
def get_training_args(
    output_dir: str | None = None,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    gradient_accumulation_steps: int = 4,
    max_steps: int = -1,
) -> TrainingArguments:
    """
    Return TrainingArguments optimized for QLoRA fine-tuning.

    Parameters
    ----------
    output_dir : str
        Directory to save checkpoints. Defaults to ADAPTER_DIR.
    num_epochs : int
        Number of training epochs.
    batch_size : int
        Per-device batch size.
    learning_rate : float
        Peak learning rate.
    gradient_accumulation_steps : int
        Accumulate gradients over N steps (simulates larger batch).
    max_steps : int
        If > 0, overrides num_epochs.
    """
    if output_dir is None:
        output_dir = str(ADAPTER_DIR)

    use_fp16 = is_gpu_available()
    has_bnb = False
    if use_fp16:
        try:
            import bitsandbytes  # noqa: F401
            has_bnb = True
        except Exception:
            has_bnb = False

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=0.01,
        max_steps=max_steps,

        # ── Precision ──
        fp16=use_fp16,
        bf16=False,

        # ── Optimization ──
        optim="paged_adamw_32bit" if (use_fp16 and has_bnb) else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=0.3,

        # ── Logging & saving ──
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,

        # ── Misc ──
        report_to="none",             # Disable W&B/MLflow
        remove_unused_columns=False,
    )
    logger.info(
        f"Training args — epochs: {num_epochs}, batch: {batch_size}, "
        f"lr: {learning_rate}, fp16: {use_fp16}"
    )
    return args
