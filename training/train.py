"""
=============================================================
VidyaMantra — training/train.py
=============================================================
Complete QLoRA fine-tuning pipeline.

Usage:
    python -m training.train                   # Full training
    python -m training.train --max_samples 500 # Quick test run
    python -m training.train --epochs 5        # Custom epochs

Pipeline:
    1. Load base model with 4-bit quantization
    2. Apply PEFT / LoRA adapters
    3. Prepare NCERT dataset
    4. Fine-tune with SFTTrainer
    5. Save adapter weights (NOT full model)
=============================================================
"""

from __future__ import annotations

import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, DataCollatorForLanguageModeling
from peft import get_peft_model, prepare_model_for_kbit_training

from training.qlora_config import get_bnb_config, get_lora_config, get_training_args
from training.preprocess import prepare_dataset
from utils.model_loader import load_tokenizer
from utils.helpers import (
    logger,
    BASE_MODEL_NAME,
    ADAPTER_DIR,
    ensure_dir,
    print_gpu_memory,
    clear_gpu_cache,
    is_gpu_available,
)


# ──────────────────────────────────────────────────────────
#  Main training function
# ──────────────────────────────────────────────────────────
def train(
    model_name: str = BASE_MODEL_NAME,
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
    max_samples: int | None = None,
    gradient_accumulation_steps: int = 4,
    max_steps: int = -1,
) -> None:
    """
    Execute the full QLoRA fine-tuning pipeline.

    Parameters
    ----------
    model_name : str
        HuggingFace base model identifier.
    num_epochs : int
        Number of training epochs.
    batch_size : int
        Per-device training batch size.
    learning_rate : float
        Peak learning rate.
    max_length : int
        Maximum token sequence length.
    max_samples : int or None
        If set, subsample dataset for quick testing.
    gradient_accumulation_steps : int
        Gradient accumulation steps.
    """
    logger.info("=" * 60)
    logger.info("  VidyaMantra — QLoRA Fine-Tuning Pipeline")
    logger.info("=" * 60)

    # ── Step 1: Load tokenizer ──
    logger.info("[Step 1/5] Loading tokenizer...")
    tokenizer = load_tokenizer(model_name)

    # ── Step 2: Prepare dataset ──
    logger.info("[Step 2/5] Preparing NCERT dataset...")
    train_dataset, eval_dataset = prepare_dataset(
        tokenizer=tokenizer,
        max_length=max_length,
        max_samples=max_samples,
    )

    # ── Step 3: Load base model with quantization ──
    logger.info("[Step 3/5] Loading base model with quantization...")
    bnb_config = get_bnb_config()

    model_kwargs = {
        "pretrained_model_name_or_path": model_name,
        "trust_remote_code": True,
    }

    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    elif is_gpu_available():
        model_kwargs["dtype"] = torch.float16
        model_kwargs["device_map"] = {"": 0}
        logger.warning("4-bit BitsAndBytes unavailable — loading base model in FP16 on CUDA.")
    else:
        model_kwargs["dtype"] = torch.float32
        model_kwargs["device_map"] = "cpu"
        logger.warning(
            "Training on CPU — this will be very slow. "
            "A CUDA GPU is strongly recommended."
        )

    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)

    # Prepare for k-bit training (freezes quantized params, casts others to FP32)
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
    elif hasattr(model, "enable_input_require_grads"):
        # Required when combining PEFT LoRA + gradient checkpointing on non-quantized models
        model.enable_input_require_grads()

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    print_gpu_memory()

    # ── Step 4: Apply LoRA adapters ──
    logger.info("[Step 4/5] Applying LoRA adapters...")
    lora_config = get_lora_config()
    model = get_peft_model(model, lora_config)

    # Print trainable parameter count
    trainable_params, total_params = 0, 0
    for _, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_pct = 100 * trainable_params / total_params
    logger.info(
        f"Trainable params: {trainable_params:,} / {total_params:,} "
        f"({trainable_pct:.2f}%)"
    )

    # ── Step 5: Train ──
    logger.info("[Step 5/5] Starting training...")
    training_args = get_training_args(
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
    )

    # Data collator for causal language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Use HuggingFace Trainer
    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Train!
    logger.info("Training started — this may take a while...")
    train_result = trainer.train()

    # Log training metrics
    logger.info(f"Training complete!")
    logger.info(f"  Total steps: {train_result.global_step}")
    logger.info(f"  Training loss: {train_result.training_loss:.4f}")

    # ── Save adapter weights ──
    logger.info("Saving PEFT adapter...")
    ensure_dir(ADAPTER_DIR)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    logger.info(f"Adapter saved to: {ADAPTER_DIR}")
    logger.info("=" * 60)
    logger.info("  Fine-tuning complete! ✓")
    logger.info(f"  Adapter location: {ADAPTER_DIR}")
    logger.info("  Run 'python app.py' to use the fine-tuned model")
    logger.info("=" * 60)

    # Cleanup
    clear_gpu_cache()


# ──────────────────────────────────────────────────────────
#  CLI entry point
# ──────────────────────────────────────────────────────────
def main():
    """Parse CLI arguments and launch training."""
    parser = argparse.ArgumentParser(
        description="VidyaMantra — QLoRA Fine-Tuning on NCERT Dataset"
    )
    parser.add_argument(
        "--model", type=str, default=BASE_MODEL_NAME,
        help=f"Base model name (default: {BASE_MODEL_NAME})"
    )
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs (default: 3)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Per-device batch size (default: 4)"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-4,
        help="Learning rate (default: 2e-4)"
    )
    parser.add_argument(
        "--max_length", type=int, default=1024,
        help="Max sequence length (default: 1024)"
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Max dataset samples for quick testing (default: use all)"
    )
    parser.add_argument(
        "--grad_accum", type=int, default=4,
        help="Gradient accumulation steps (default: 4)"
    )
    parser.add_argument(
        "--max_steps", type=int, default=-1,
        help="Override num_epochs with a fixed number of optimizer steps (default: -1)"
    )

    args = parser.parse_args()

    train(
        model_name=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        max_samples=args.max_samples,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
