"""
=============================================================
VidyaMantra — training/preprocess.py
=============================================================
Dataset loading and preprocessing for the NCERT dataset.

Pipeline:
  1. Load KadamParth/Ncert_dataset from HuggingFace
  2. Auto-detect column names
  3. Format into instruction-tuning chat templates
  4. Tokenize with the model's tokenizer
  5. Split into train/validation sets
=============================================================
"""

from __future__ import annotations

from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer

from utils.helpers import logger, BASE_MODEL_NAME
from utils.prompt_builder import build_training_prompt


# ──────────────────────────────────────────────────────────
#  Column name detection
# ──────────────────────────────────────────────────────────
# The NCERT dataset may have various column naming conventions.
# We try common patterns and map them to standard names.

QUESTION_ALIASES = ["question", "Question", "query", "input", "prompt", "instruction"]
ANSWER_ALIASES = ["answer", "Answer", "response", "output", "target", "completion"]
CONTEXT_ALIASES = ["context", "Context", "Explanation", "explanation", "passage", "text", "content", "paragraph"]


def _find_column(columns: list[str], aliases: list[str]) -> str | None:
    """Find the first matching column name from a list of aliases."""
    for alias in aliases:
        if alias in columns:
            return alias
    return None


# ──────────────────────────────────────────────────────────
#  Dataset loading
# ──────────────────────────────────────────────────────────
def load_ncert_dataset(
    dataset_name: str = "KadamParth/Ncert_dataset",
    split: str | None = None,
) -> Dataset:
    """
    Load the NCERT dataset from HuggingFace Hub.

    Parameters
    ----------
    dataset_name : str
        HuggingFace dataset identifier.
    split : str or None
        Specific split to load. If None, loads default split.

    Returns
    -------
    Dataset
    """
    logger.info(f"Loading dataset: {dataset_name}")

    try:
        ds = load_dataset(dataset_name)

        # Handle DatasetDict — pick the first available split
        if isinstance(ds, DatasetDict):
            available_splits = list(ds.keys())
            logger.info(f"Available splits: {available_splits}")

            if split and split in ds:
                dataset = ds[split]
            elif "train" in ds:
                dataset = ds["train"]
            else:
                # Use first available split
                dataset = ds[available_splits[0]]
                logger.info(f"Using split: {available_splits[0]}")
        else:
            dataset = ds

        logger.info(f"Dataset loaded — {len(dataset)} examples")
        logger.info(f"Columns: {dataset.column_names}")

        return dataset

    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise


# ──────────────────────────────────────────────────────────
#  Formatting into instruction-tuning format
# ──────────────────────────────────────────────────────────
def format_dataset(dataset: Dataset) -> Dataset:
    """
    Convert raw NCERT dataset into instruction-tuning format.

    Auto-detects question, answer, and context columns, then
    creates a 'formatted_text' column using the TinyLlama
    chat template.

    Parameters
    ----------
    dataset : Dataset
        Raw NCERT dataset.

    Returns
    -------
    Dataset
        Dataset with 'formatted_text' column added.
    """
    columns = dataset.column_names
    logger.info(f"Detecting columns from: {columns}")

    question_col = _find_column(columns, QUESTION_ALIASES)
    answer_col = _find_column(columns, ANSWER_ALIASES)
    context_col = _find_column(columns, CONTEXT_ALIASES)

    if question_col is None or answer_col is None:
        # Fallback: if dataset has a single text column, treat it as text completion
        if "text" in columns:
            logger.info("Using 'text' column as pre-formatted text")
            dataset = dataset.rename_column("text", "formatted_text")
            return dataset
        else:
            raise ValueError(
                f"Cannot detect question/answer columns. Found: {columns}. "
                f"Expected at least columns matching: {QUESTION_ALIASES} and {ANSWER_ALIASES}"
            )

    logger.info(
        f"Detected — question: '{question_col}', answer: '{answer_col}', "
        f"context: '{context_col or 'None'}'"
    )

    def _format_example(example: dict) -> dict:
        """Format a single example into chat template."""
        question = str(example.get(question_col, "")).strip()
        answer = str(example.get(answer_col, "")).strip()
        context_parts = []
        grade = example.get("grade")
        subject = example.get("subject")
        topic = example.get("Topic") or example.get("topic")
        if grade and subject:
            header = f"NCERT Class {grade} {subject}"
            if topic:
                header += f" — Topic: {topic}"
            context_parts.append(header)
        if context_col:
            ctx = str(example.get(context_col, "")).strip()
            if ctx:
                context_parts.append(ctx)
        context = "\n".join(context_parts) if context_parts else None

        # Skip empty examples
        if not question or not answer:
            return {"formatted_text": ""}

        formatted = build_training_prompt(
            question=question,
            answer=answer,
            context=context,
        )
        return {"formatted_text": formatted}

    dataset = dataset.map(
        _format_example,
        desc="Formatting dataset into chat template",
    )

    # Remove empty examples
    dataset = dataset.filter(
        lambda x: len(x["formatted_text"].strip()) > 0,
        desc="Filtering empty examples",
    )

    logger.info(f"Formatted dataset — {len(dataset)} valid examples")
    return dataset


# ──────────────────────────────────────────────────────────
#  Tokenization
# ──────────────────────────────────────────────────────────
def tokenize_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    max_length: int = 1024,
) -> Dataset:
    """
    Tokenize the formatted dataset.

    Parameters
    ----------
    dataset : Dataset
        Must have a 'formatted_text' column.
    tokenizer : AutoTokenizer
    max_length : int
        Maximum sequence length for truncation.

    Returns
    -------
    Dataset
        Tokenized dataset with input_ids, attention_mask, labels.
    """
    logger.info(f"Tokenizing dataset (max_length={max_length})")

    def _tokenize(examples: dict) -> dict:
        """Tokenize a batch of examples."""
        tokenized = tokenizer(
            examples["formatted_text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,  # Return lists for dataset compatibility
        )
        # For causal LM, labels = input_ids (model learns to predict next token)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_dataset = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    logger.info(f"Tokenization complete — {len(tokenized_dataset)} examples")
    return tokenized_dataset


# ──────────────────────────────────────────────────────────
#  Full preprocessing pipeline
# ──────────────────────────────────────────────────────────
def prepare_dataset(
    tokenizer: AutoTokenizer,
    max_length: int = 1024,
    test_size: float = 0.1,
    max_samples: int | None = None,
) -> tuple[Dataset, Dataset]:
    """
    End-to-end preprocessing: load → format → tokenize → split.

    Parameters
    ----------
    tokenizer : AutoTokenizer
    max_length : int
        Max sequence length.
    test_size : float
        Fraction of data reserved for validation.
    max_samples : int or None
        If set, use only this many samples (for quick testing).

    Returns
    -------
    tuple[Dataset, Dataset]
        (train_dataset, eval_dataset)
    """
    # Step 1: Load
    raw_dataset = load_ncert_dataset()

    # Step 2: Optionally subsample for quick testing
    if max_samples and len(raw_dataset) > max_samples:
        raw_dataset = raw_dataset.shuffle(seed=42).select(range(max_samples))
        logger.info(f"Subsampled to {max_samples} examples for quick training")

    # Step 3: Format
    formatted = format_dataset(raw_dataset)

    # Step 4: Tokenize
    tokenized = tokenize_dataset(formatted, tokenizer, max_length=max_length)

    # Step 5: Train/eval split
    num_samples = len(tokenized)
    val_size = int(num_samples * test_size)
    if val_size < 1 and num_samples >= 2:
        val_size = 1

    if val_size >= 1:
        split = tokenized.train_test_split(test_size=val_size, seed=42)
        train_dataset = split["train"]
        eval_dataset = split["test"]
    else:
        train_dataset = tokenized
        eval_dataset = tokenized

    logger.info(
        f"Final split — Train: {len(train_dataset)}, "
        f"Eval: {len(eval_dataset)}"
    )

    return train_dataset, eval_dataset
