"""VidyaMantra configuration package."""
from config.generation_config import (
    get_generation_config,
    validate_generation_config,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    REPETITION_PENALTY,
    MAX_NEW_TOKENS,
    DO_SAMPLE,
    RANDOM_SEED,
)
