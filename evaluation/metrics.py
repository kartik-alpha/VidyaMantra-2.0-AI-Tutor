"""
=============================================================
VidyaMantra — evaluation/metrics.py
=============================================================
Evaluation metrics: BLEU, ROUGE-L, F1, and confidence scoring.
=============================================================
"""
from __future__ import annotations
import re
from collections import Counter
from utils.helpers import logger


def compute_bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """Compute BLEU score (1 to max_n grams) between prediction and reference."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    scores = []
    for n in range(1, max_n + 1):
        pred_ngrams = _get_ngrams(pred_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)
        if not pred_ngrams:
            scores.append(0.0)
            continue
        matches = sum((pred_ngrams & ref_ngrams).values())
        total = sum(pred_ngrams.values())
        if total > 0:
            precision = matches / total
            if precision == 0.0:
                precision = 0.1 / total  # Apply smoothing for zero matches
            scores.append(precision)
        else:
            scores.append(1e-9)

    # Geometric mean of n-gram precisions
    import math
    log_avg = sum(math.log(s) for s in scores) / len(scores)

    # Brevity penalty
    bp = min(1.0, len(pred_tokens) / len(ref_tokens)) if ref_tokens else 0.0
    bleu = bp * math.exp(log_avg)
    return round(bleu, 4)


def compute_rouge_l(prediction: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-L (Longest Common Subsequence) scores."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs_len = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs_len / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def compute_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 score."""
    pred_tokens = set(_tokenize(prediction))
    ref_tokens = set(_tokenize(reference))
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = pred_tokens & ref_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return round(f1, 4)


def compute_all_metrics(prediction: str, reference: str) -> dict:
    """Compute all metrics at once."""
    return {
        "bleu": compute_bleu(prediction, reference),
        "rouge_l": compute_rouge_l(prediction, reference),
        "f1": compute_f1(prediction, reference),
    }


def detect_hallucination(response: str, context_chunks: list[str], threshold: float = 0.3) -> dict:
    """
    Simple hallucination detection by measuring how much of the
    response is grounded in the provided context.
    """
    if not context_chunks:
        return {"grounded_ratio": 0.0, "hallucination_risk": "unknown", "detail": "No context provided"}

    response_tokens = set(_tokenize(response))
    context_text = " ".join(context_chunks)
    context_tokens = set(_tokenize(context_text))

    if not response_tokens:
        return {"grounded_ratio": 0.0, "hallucination_risk": "high", "detail": "Empty response"}

    # Remove common stop words for more meaningful comparison
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or", "but", "it", "this", "that", "with", "as", "by", "from"}
    response_meaningful = response_tokens - stop_words
    context_meaningful = context_tokens - stop_words

    if not response_meaningful:
        return {"grounded_ratio": 0.0, "hallucination_risk": "unknown", "detail": "Only stop words"}

    grounded = response_meaningful & context_meaningful
    ratio = len(grounded) / len(response_meaningful)

    if ratio >= 0.5:
        risk = "low"
    elif ratio >= threshold:
        risk = "medium"
    else:
        risk = "high"

    return {"grounded_ratio": round(ratio, 4), "hallucination_risk": risk, "detail": f"{len(grounded)}/{len(response_meaningful)} content words grounded in context"}


# ── Internal helpers ──
def _tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())

def _get_ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

def _lcs_length(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                curr[j] = prev[j-1] + 1
            else:
                curr[j] = max(prev[j], curr[j-1])
        prev = curr
    return prev[n]
