"""VidyaMantra core educational engine."""
from core.source_router import get_source_router, KnowledgeSourceRouter, SourceType, RoutingDecision
from core.learning_modes import LearningMode, MODE_PROFILES, build_personalized_prompt, safe_eval_math
from core.answer_generator import AnswerGenerationEngine, GenerationResult
