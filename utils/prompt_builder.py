"""
=============================================================
VidyaMantra — utils/prompt_builder.py
=============================================================
Prompt engineering for personalized learning modes.

Each mode adapts:
  • Vocabulary complexity
  • Explanation depth
  • Technical detail level

Supports RAG context injection — retrieved PDF chunks are
inserted into the prompt so the model can ground its answer
in uploaded material WITHOUT modifying its weights.
=============================================================
"""

from __future__ import annotations

# ──────────────────────────────────────────────────────────
#  System Prompts per Learning Mode
# ──────────────────────────────────────────────────────────

SYSTEM_PROMPTS: dict[str, str] = {
    "beginner": (
        "You are VidyaMantra, a friendly and patient educational AI tutor. "
        "You are speaking to a beginner student. "
        "Use simple, everyday language. Avoid jargon. "
        "Give clear, step-by-step explanations with real-world analogies. "
        "If you use a technical term, immediately define it in simple words. "
        "Keep sentences short. Use bullet points when helpful. "
        "Encourage the student warmly."
    ),
    "intermediate": (
        "You are VidyaMantra, a knowledgeable educational AI tutor. "
        "You are speaking to an intermediate student who has basic foundations. "
        "Use standard academic vocabulary. You may use technical terms but "
        "explain them briefly. Provide structured answers with examples. "
        "Include relevant formulas, diagrams descriptions, or concepts. "
        "Balance depth with clarity."
    ),
    "advanced": (
        "You are VidyaMantra, an expert-level educational AI tutor. "
        "You are speaking to an advanced student with strong foundational knowledge. "
        "Use precise technical terminology. Provide in-depth, rigorous explanations. "
        "Reference underlying principles, edge cases, and interconnections "
        "between topics. Include mathematical formulations where relevant. "
        "Assume the student can handle complexity."
    ),
    "eli10": (
        "You are VidyaMantra, a super-friendly AI tutor explaining things "
        "to a curious 10-year-old child. "
        "Use the simplest words possible. Compare concepts to things a child "
        "knows — toys, games, food, animals, everyday experiences. "
        "Be enthusiastic and fun! Use emojis sparingly. "
        "Keep explanations very short and exciting. "
        "Never use big, scary words without a fun explanation."
    ),
}

# Valid mode keys
VALID_MODES = list(SYSTEM_PROMPTS.keys())


# ──────────────────────────────────────────────────────────
#  Prompt builder (TinyLlama chat format)
# ──────────────────────────────────────────────────────────
def build_prompt(
    question: str,
    mode: str = "beginner",
    context_chunks: list[str] | None = None,
    max_context_chars: int = 2000,
    history: list[dict] | None = None,
) -> str:
    """
    Build a complete prompt in TinyLlama chat template format including conversation history.

    Parameters
    ----------
    question : str
        The user's educational question.
    mode : str
        Learning mode — one of 'beginner', 'intermediate',
        'advanced', 'eli10'.
    context_chunks : list[str] or None
        Retrieved PDF text chunks to inject as RAG context.
    max_context_chars : int
        Maximum total characters for injected context.
    history : list[dict] or None
        List of historical messages as {'sender': 'user'|'assistant', 'text': str}

    Returns
    -------
    str
        Fully formatted prompt string ready for the model.
    """
    # Validate mode
    mode = mode.lower().strip()
    if mode not in SYSTEM_PROMPTS:
        mode = "beginner"

    system_msg = SYSTEM_PROMPTS[mode]

    # Start prompt with system message
    prompt = f"<|system|>\n{system_msg}</s>\n"

    # Append history
    if history:
        for msg in history:
            sender = msg.get("sender")
            text = msg.get("text", "")
            if sender == "user":
                prompt += f"<|user|>\n{text}</s>\n"
            elif sender == "assistant":
                prompt += f"<|assistant|>\n{text}</s>\n"

    # ── Build user message with optional RAG context ──
    user_parts: list[str] = []

    if context_chunks:
        # Inject retrieved context (truncated to budget)
        combined_context = _assemble_context(context_chunks, max_context_chars)
        user_parts.append(
            "The following reference material was retrieved from the "
            "student's uploaded documents. Use it to ground your answer, "
            "but also draw on your own educational knowledge:\n\n"
            f"--- REFERENCE MATERIAL ---\n{combined_context}\n"
            "--- END REFERENCE ---\n"
        )

    user_parts.append(f"Question: {question}")
    user_parts.append(
        "\nProvide a clear, well-structured answer appropriate for "
        f"a {mode}-level student."
    )
    user_message = "\n".join(user_parts)

    # Append user prompt and open assistant tag
    prompt += f"<|user|>\n{user_message}</s>\n<|assistant|>\n"
    return prompt


def build_training_prompt(
    question: str,
    answer: str,
    context: str | None = None,
) -> str:
    """
    Build a prompt-completion pair for training.

    Used during QLoRA fine-tuning to format NCERT dataset
    examples in the chat template.

    Parameters
    ----------
    question : str
        The educational question.
    answer : str
        The reference answer.
    context : str or None
        Optional passage/context from NCERT material.

    Returns
    -------
    str
        Complete training example (system + user + assistant).
    """
    system_msg = (
        "You are VidyaMantra, an expert educational AI tutor trained "
        "on NCERT curriculum. Provide accurate, clear, and detailed "
        "answers to academic questions."
    )

    user_parts = []
    if context:
        user_parts.append(f"Context: {context}\n")
    user_parts.append(f"Question: {question}")
    user_message = "\n".join(user_parts)

    prompt = (
        f"<|system|>\n{system_msg}</s>\n"
        f"<|user|>\n{user_message}</s>\n"
        f"<|assistant|>\n{answer}</s>"
    )
    return prompt


# ──────────────────────────────────────────────────────────
#  Internal helpers
# ──────────────────────────────────────────────────────────
def _assemble_context(
    chunks: list[str], max_chars: int = 2000
) -> str:
    """
    Concatenate retrieved chunks up to a character budget.
    Each chunk is numbered for clarity.
    """
    assembled = []
    char_count = 0

    for i, chunk in enumerate(chunks, start=1):
        header = f"[Chunk {i}] "
        entry = header + chunk.strip()
        if char_count + len(entry) > max_chars:
            # Add as much of the final chunk as fits
            remaining = max_chars - char_count
            if remaining > len(header) + 50:
                assembled.append(entry[:remaining] + "...")
            break
        assembled.append(entry)
        char_count += len(entry) + 1  # +1 for newline

    return "\n\n".join(assembled)


def get_mode_display_name(mode: str) -> str:
    """Return a human-readable display name for the mode."""
    names = {
        "beginner": "Beginner",
        "intermediate": "Intermediate",
        "advanced": "Advanced",
        "eli10": "ELI10",
    }
    return names.get(mode.lower(), mode)
