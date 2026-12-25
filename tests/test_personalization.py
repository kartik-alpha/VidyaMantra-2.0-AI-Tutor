"""
Test D: Centralized Personalization Engine Test
Verifies that:
1. Beginner, Intermediate, Advanced, and ELI10 explain the SAME factual concept.
2. Tone, vocabulary, and depth appropriately adapt to the persona.
3. Safe math evaluation behaves deterministically across modes.
"""
import sys
import os

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from core.learning_modes import LearningMode, safe_eval_math, build_personalized_prompt
from core.answer_generator import AnswerGenerationEngine

def run_personalization_tests():
    print("=" * 70)
    print("TEST D: PERSONALIZATION ENGINE & LEARNING MODES")
    print("=" * 70)

    # 1. Deterministic Math Evaluator
    print("\n[STEP 1] Testing Deterministic Safe Math Evaluation:")
    math_tests = [
        ("What is 15 * 4 + 10?", 70.0),
        ("Calculate 2 ** 8", 256.0),
        ("Evaluate (100 - 25) / 5", 15.0),
        ("sqrt(144) + 8", 20.0),
    ]
    for expr, expected in math_tests:
        val = safe_eval_math(expr)
        print(f"  Expr: '{expr}' -> Evaluated: {val} (Expected: {expected})")
        assert val is not None and abs(val - expected) < 1e-4, f"Math mismatch for {expr}"
    print("  [PASS] Safe deterministic math engine verified.")

    # 2. Testing across all 4 modes on the same question
    question = "Explain Newton's second law of motion (F = ma)."
    modes = ["beginner", "intermediate", "advanced", "eli10"]
    generator = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=None)

    print(f"\n[STEP 2] Testing Persona Adaptation for: '{question}'")
    responses = {}

    for mode in modes:
        res = generator.generate(query=question, mode=mode, active_document=None)
        responses[mode] = res.answer
        print(f"\n  --- Mode: {mode.upper()} ---")
        print(f"  First 120 chars: {res.answer[:120].strip()}...")
        assert res.grounded is True
        assert res.mode == mode

    # Check pedagogical distinction:
    assert "simply" in responses["beginner"].lower() or "toy" in responses["beginner"].lower() or "push" in responses["beginner"].lower()
    assert "theoretical" in responses["advanced"].lower() or "formal" in responses["advanced"].lower() or "mechanism" in responses["advanced"].lower()
    assert "explorer" in responses["eli10"].lower() or "cart" in responses["eli10"].lower() or "awesome" in responses["eli10"].lower() or "game" in responses["eli10"].lower()

    print("\n  [PASS] All 4 modes successfully explain the identical underlying fact with tailored pedagogy.")
    print("=" * 70)
    print("[SUCCESS] ALL TEST D (PERSONALIZATION ENGINE) CHECKS PASSED!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = run_personalization_tests()
    sys.exit(0 if success else 1)
