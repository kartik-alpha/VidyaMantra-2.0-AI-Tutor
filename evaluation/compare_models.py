"""
=============================================================
VidyaMantra — evaluation/compare_models.py
=============================================================
Compare base model vs. fine-tuned model vs. fine-tuned+RAG.
Generates accuracy tables and hallucination analysis.

Usage: python -m evaluation.compare_models
=============================================================
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import compute_all_metrics, detect_hallucination
from utils.helpers import logger


# ── Sample evaluation questions (NCERT-style) ──
EVAL_QUESTIONS = [
    {
        "question": "What is photosynthesis?",
        "reference": "Photosynthesis is the process by which green plants use sunlight, carbon dioxide, and water to produce glucose and oxygen. It occurs in the chloroplasts of plant cells.",
    },
    {
        "question": "Explain Newton's second law of motion.",
        "reference": "Newton's second law states that the force acting on an object is equal to the mass of the object multiplied by its acceleration. Mathematically, F = ma.",
    },
    {
        "question": "What is the structure of an atom?",
        "reference": "An atom consists of a nucleus containing protons and neutrons, surrounded by electrons orbiting in shells. The number of protons defines the element.",
    },
    {
        "question": "Describe the water cycle.",
        "reference": "The water cycle involves evaporation of water from surfaces, condensation into clouds, precipitation as rain or snow, and collection in bodies of water, repeating continuously.",
    },
    {
        "question": "What is democracy?",
        "reference": "Democracy is a form of government where power is vested in the people, who exercise it directly or through elected representatives. It ensures equal rights and free elections.",
    },
]


def compare_responses(
    responses_base: list[str],
    responses_finetuned: list[str],
    responses_rag: list[str],
    references: list[str],
    context_chunks_list: list[list[str]] | None = None,
) -> dict:
    """
    Compare three model variants across all metrics.

    Returns a structured comparison report.
    """
    report = {"base": [], "finetuned": [], "rag": []}

    for i, ref in enumerate(references):
        for key, responses in [("base", responses_base), ("finetuned", responses_finetuned), ("rag", responses_rag)]:
            pred = responses[i] if i < len(responses) else ""
            metrics = compute_all_metrics(pred, ref)

            # Hallucination analysis for RAG
            if key == "rag" and context_chunks_list and i < len(context_chunks_list):
                hall = detect_hallucination(pred, context_chunks_list[i])
                metrics["hallucination"] = hall

            report[key].append(metrics)

    return report


def print_comparison_table(report: dict, questions: list[dict] | None = None):
    """Print a formatted comparison table."""
    questions = questions or EVAL_QUESTIONS

    print("\n" + "=" * 80)
    print("  VidyaMantra — Model Comparison Report")
    print("=" * 80)

    for i, q in enumerate(questions):
        print(f"\n{'─' * 60}")
        print(f"Q{i+1}: {q['question']}")
        print(f"{'─' * 60}")

        for model_name in ["base", "finetuned", "rag"]:
            if i < len(report.get(model_name, [])):
                m = report[model_name][i]
                rouge_f1 = m.get("rouge_l", {}).get("f1", 0.0)
                print(f"  [{model_name:>10}] BLEU: {m.get('bleu', 0):.4f} | ROUGE-L F1: {rouge_f1:.4f} | F1: {m.get('f1', 0):.4f}", end="")
                if "hallucination" in m:
                    print(f" | Hallucination: {m['hallucination']['hallucination_risk']}", end="")
                print()

    # Averages
    print(f"\n{'=' * 80}")
    print("  AVERAGES")
    print(f"{'=' * 80}")
    for model_name in ["base", "finetuned", "rag"]:
        entries = report.get(model_name, [])
        if not entries:
            continue
        avg_bleu = sum(e.get("bleu", 0) for e in entries) / len(entries)
        avg_rouge = sum(e.get("rouge_l", {}).get("f1", 0) for e in entries) / len(entries)
        avg_f1 = sum(e.get("f1", 0) for e in entries) / len(entries)
        print(f"  [{model_name:>10}] BLEU: {avg_bleu:.4f} | ROUGE-L F1: {avg_rouge:.4f} | F1: {avg_f1:.4f}")

    print(f"\n{'=' * 80}\n")


def run_evaluation_demo():
    """Run a demo evaluation with sample data (no model required)."""
    logger.info("Running evaluation demo with sample data...")

    # Simulated responses for demonstration
    references = [q["reference"] for q in EVAL_QUESTIONS]
    base_responses = [
        "Photosynthesis is when plants make food from light.",
        "Force equals mass times acceleration.",
        "Atoms have protons, neutrons, and electrons.",
        "Water evaporates, forms clouds, and rains down.",
        "Democracy means rule by the people.",
    ]
    ft_responses = [
        "Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen in their chloroplasts.",
        "Newton's second law of motion states that F = ma, where force equals mass multiplied by acceleration.",
        "An atom has a central nucleus with protons and neutrons, and electrons orbit around it in energy levels.",
        "The water cycle consists of evaporation, condensation into clouds, precipitation, and collection in water bodies.",
        "Democracy is a system of government where citizens exercise power through elected representatives with equal rights.",
    ]
    rag_responses = [
        "Photosynthesis is the biological process occurring in chloroplasts of green plants where sunlight energy converts CO2 and water into glucose and oxygen.",
        "According to Newton's second law, the net force on an object equals its mass times acceleration (F = ma).",
        "An atom consists of a nucleus containing protons and neutrons, with electrons orbiting in shells. The atomic number equals the number of protons.",
        "The water cycle is a continuous process of evaporation from water bodies, condensation forming clouds, precipitation as rain or snow, and collection.",
        "Democracy is a form of government in which power is vested in the people who exercise it through free elections and elected representatives.",
    ]
    context_chunks = [
        ["Photosynthesis occurs in chloroplasts", "Plants use sunlight, CO2, and water"],
        ["Newton's laws describe motion", "F = ma is the second law"],
        ["Atoms contain protons, neutrons, electrons", "Atomic number equals protons"],
        ["Water cycle: evaporation, condensation, precipitation", "Continuous natural process"],
        ["Democracy: government by the people", "Free elections and equal rights"],
    ]

    report = compare_responses(base_responses, ft_responses, rag_responses, references, context_chunks)
    print_comparison_table(report)
    return report


if __name__ == "__main__":
    run_evaluation_demo()
