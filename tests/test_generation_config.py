"""
Test E: Generation Configuration Propagation Test
Verifies:
1. Generation config values are read from config/generation_config.py.
2. Modifying TEMPERATURE dynamically updates get_generation_config().
3. Inference logging captures the exact active temperature.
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

import config.generation_config as gen_cfg_mod
from config.generation_config import get_generation_config
from core.answer_generator import AnswerGenerationEngine

def run_generation_config_tests():
    print("=" * 70)
    print("TEST E: GENERATION CONFIGURATION & HYPERPARAMETER PROPAGATION")
    print("=" * 70)

    # 1. Check default config
    cfg_initial = get_generation_config()
    orig_temp = cfg_initial["temperature"]
    print(f"\n[STEP 1] Initial Configuration:")
    print(f"  Temperature: {orig_temp}")
    print(f"  Top-P: {cfg_initial['top_p']}")
    print(f"  Top-K: {cfg_initial['top_k']}")
    print(f"  Repetition Penalty: {cfg_initial['repetition_penalty']}")
    print(f"  Random Seed: {cfg_initial['random_seed']}")
    assert "temperature" in cfg_initial

    # 2. Test hot-reload / dynamic update
    test_temp = 0.35
    print(f"\n[STEP 2] Modifying TEMPERATURE to {test_temp} via set_generation_parameter...")
    gen_cfg_mod.set_generation_parameter("temperature", test_temp)
    
    cfg_updated = get_generation_config()
    print(f"  Updated get_generation_config()['temperature']: {cfg_updated['temperature']}")
    assert abs(cfg_updated["temperature"] - test_temp) < 1e-4

    # 3. Test propagation into AnswerGenerationEngine
    generator = AnswerGenerationEngine(model=None, tokenizer=None, document_retriever=None)
    res = generator.generate(query="What is force?", mode="intermediate")
    
    print(f"\n[STEP 3] Verifying propagation into generation result:")
    print(f"  Generation result temp: {res.generation_config.get('temperature')}")
    assert abs(res.generation_config.get("temperature") - test_temp) < 1e-4
    print("  [PASS] Temperature successfully propagated to engine result!")

    # Restore original temperature
    gen_cfg_mod.set_generation_parameter("temperature", orig_temp)
    print(f"\n[STEP 4] Restored temperature back to {orig_temp}")
    assert get_generation_config()["temperature"] == orig_temp

    print("=" * 70)
    print("[SUCCESS] ALL TEST E (GENERATION CONFIGURATION) CHECKS PASSED!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = run_generation_config_tests()
    sys.exit(0 if success else 1)
