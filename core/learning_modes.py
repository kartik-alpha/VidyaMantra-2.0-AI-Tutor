"""
=============================================================
VidyaMantra — core/learning_modes.py
=============================================================
Centralized Personalized Learning Engine.
Enforces four distinct pedagogical styles across the SAME underlying
academic facts and retrieved source context:

1. BEGINNER: Clear definitions, everyday language, step-by-step logic,
   simple analogies, technical terms defined before use.
2. INTERMEDIATE: Standard academic terminology, structured conceptual
   explanations, relationships between concepts, appropriate formulas.
3. ADVANCED: Technical rigor, detailed mechanisms, mathematical
   derivations, assumptions & edge cases, formal equations.
4. ELI10: Plain childlike vocabulary, relatable real-world analogies
   (toys, games, sports, food), short sentences, zero unexplained jargon.

CRITICAL RULE:
All four modes explain the EXACT SAME underlying ground-truth facts.
Only vocabulary complexity, depth of reasoning, and pedagogical framing change.
=============================================================
"""

from __future__ import annotations
import ast
import operator
import math
import re
from enum import Enum
from dataclasses import dataclass
from utils.helpers import logger


VIDYAMANTRA_IDENTITY = (
    "You are VidyaMantra, a personalized AI learning companion designed to help "
    "students understand, explore and master concepts through adaptive teaching."
)


class LearningMode(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    ELI10 = "eli10"


@dataclass
class ModeProfile:
    name: str
    display_title: str
    target_audience: str
    tone: str
    vocabulary_level: str
    math_depth: str
    pedagogy_instructions: str


MODE_PROFILES: dict[LearningMode, ModeProfile] = {
    LearningMode.BEGINNER: ModeProfile(
        name="beginner",
        display_title="Beginner Mode",
        target_audience="Students learning a concept for the first time",
        tone="Warm, encouraging, patient, and step-by-step",
        vocabulary_level="Everyday, accessible language; all technical terms defined simply before use",
        math_depth="Intuitive arithmetic only; conceptual understanding prioritized over raw equations",
        pedagogy_instructions=(
            "1. Start with a crystal-clear, intuitive 1-sentence definition using everyday words.\n"
            "2. Break down the concept into 2 to 3 step-by-step building blocks.\n"
            "3. Use a familiar real-world analogy (e.g., kicking a ball, boiling water, riding a bicycle).\n"
            "4. If any technical term must be mentioned, define it immediately in plain English.\n"
            "5. Keep sentences concise. Use neat bullet points.\n"
            "6. Preserve all accurate scientific and curriculum facts from the reference context — do not drop facts."
        ),
    ),
    LearningMode.INTERMEDIATE: ModeProfile(
        name="intermediate",
        display_title="Intermediate Mode",
        target_audience="Students with foundational knowledge seeking structured mastery",
        tone="Academic, structured, clear, and informative",
        vocabulary_level="Standard textbook academic vocabulary and established scientific terms",
        math_depth="Standard formulas with clearly labeled variables, units, and practical substitutions",
        pedagogy_instructions=(
            "1. Provide a formal academic definition using standard curriculum terminology.\n"
            "2. Present a structured explanation with key principles, mechanisms, and classifications.\n"
            "3. State any relevant mathematical formulas (e.g., F = ma) with all variables and SI units defined.\n"
            "4. Provide a realistic academic or laboratory example demonstrating the concept in action.\n"
            "5. Connect the topic to related curriculum concepts.\n"
            "6. Ensure strict factual alignment with the retrieved reference material."
        ),
    ),
    LearningMode.ADVANCED: ModeProfile(
        name="advanced",
        display_title="Advanced Mode",
        target_audience="Advanced scholars, competitive exam students, and in-depth researchers",
        tone="Rigorous, formal, comprehensive, and analytical",
        vocabulary_level="Precise scientific, technical, and mathematical terminology",
        math_depth="Full mathematical derivations, vector/calculus relationships, dimensional analysis, edge cases",
        pedagogy_instructions=(
            "1. Formulate a rigorous, comprehensive theoretical statement of the concept.\n"
            "2. Detail the exact physical/chemical/mathematical mechanisms operating at microscopic or systemic scales.\n"
            "3. Include formal mathematical formulations, vector notation, or derivations where academically relevant.\n"
            "4. Critically analyze assumptions, operational constraints, boundary conditions, and limiting edge cases.\n"
            "5. Synthesize interconnections with advanced domain principles and experimental verifications.\n"
            "6. Ground every assertion strictly in verified curriculum/document facts without hand-waving."
        ),
    ),
    LearningMode.ELI10: ModeProfile(
        name="eli10",
        display_title="ELI10 Mode (Explain Like I'm 10)",
        target_audience="Curious 10-year-old child who loves vivid, fun, relatable explanations",
        tone="Enthusiastic, playful, exciting, and wonderfully simple",
        vocabulary_level="Elementary vocabulary, zero scary or unexplained technical jargon",
        math_depth="No complicated math; counting and playful size/weight comparisons only",
        pedagogy_instructions=(
            "1. Hook the student with an exciting, relatable hook or mystery.\n"
            "2. Compare the concept directly to things a 10-year-old loves: toys, video games, sports, pets, playground swings, or snacks.\n"
            "3. Use very short, punchy sentences that are fun to read.\n"
            "4. Never use an unexplained big word. If introducing a word like 'acceleration', say '(that's just a fancy word for speeding up!)'.\n"
            "5. Keep the science 100% true and accurate — make it simple to understand without being wrong!"
        ),
    ),
}


# ──────────────────────────────────────────────────────────
#  Deterministic Calculation Engine
# ──────────────────────────────────────────────────────────
# Safe mathematical evaluator supporting arithmetic and basic science formulas
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def safe_eval_math(expr: str) -> float | None:
    """
    Safely evaluate a mathematical string without using eval() or exec().
    Supports +, -, *, /, ^, **. Also extracts arithmetic expressions from question prompts.
    Returns evaluated float or None if invalid.
    """
    if not expr or not isinstance(expr, str):
        return None
    cleaned = expr.strip()
    # Strip trailing punctuation
    cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()
    # Strip common leading question prefixes
    cleaned = re.sub(r"^(?:what\s+is|calculate|evaluate|compute|find|solve)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    # Replace power and sqrt
    cleaned = cleaned.replace("^", "**")
    cleaned = re.sub(r"sqrt\s*\(([^)]+)\)", r"(\1)**0.5", cleaned, flags=re.IGNORECASE)
    try:
        def _eval_node(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            elif isinstance(node, ast.BinOp):
                op_type = type(node.op)
                if op_type in _SAFE_OPERATORS:
                    left = _eval_node(node.left)
                    right = _eval_node(node.right)
                    return _SAFE_OPERATORS[op_type](left, right)
            elif isinstance(node, ast.UnaryOp):
                op_type = type(node.op)
                if op_type in _SAFE_OPERATORS:
                    return _SAFE_OPERATORS[op_type](_eval_node(node.operand))
            raise ValueError("Unsupported AST node")

        tree = ast.parse(cleaned, mode="eval")
        return float(_eval_node(tree.body))
    except Exception:
        return None


# ──────────────────────────────────────────────────────────
#  Personalized Prompt Construction
# ──────────────────────────────────────────────────────────
def build_personalized_prompt(
    question: str,
    mode: str | LearningMode = LearningMode.BEGINNER,
    context_chunks: list[str] | None = None,
    source_type: str = "NCERT",
    citations: list[str] | None = None,
    history: list[dict] | None = None,
    max_context_chars: int = 2400,
) -> str:
    """
    Construct a complete chat prompt adhering to the TinyLlama template.
    Injects source-grounded reference text, verified citations, and pedagogical instructions.
    """
    if isinstance(mode, str):
        try:
            mode_enum = LearningMode(mode.lower().strip())
        except ValueError:
            mode_enum = LearningMode.BEGINNER
    else:
        mode_enum = mode

    profile = MODE_PROFILES[mode_enum]

    # Assemble System Message
    system_parts = [
        f"You are VidyaMantra, a world-class personalized AI educational tutor.",
        f"Active Learning Mode: {profile.display_title.upper()}.",
        f"Audience: {profile.target_audience}.",
        f"Tone: {profile.tone}.",
        f"Vocabulary Level: {profile.vocabulary_level}.",
        f"Pedagogical Guidelines:\n{profile.pedagogy_instructions}",
        "CORE GROUNDING RULE: Base your explanation strictly on the provided Reference Material. "
        "Do not invent facts, citations, or formulas outside the verified reference text.",
    ]
    system_msg = "\n\n".join(system_parts)

    prompt = f"<|system|>\n{system_msg}</s>\n"

    # Append historical conversational context if present
    if history:
        for turn in history[-4:]:
            sender = turn.get("sender", "user")
            txt = turn.get("text", "").strip()
            if sender == "user":
                prompt += f"<|user|>\n{txt}</s>\n"
            elif sender == "assistant":
                prompt += f"<|assistant|>\n{txt}</s>\n"

    # Build User Message with Grounded Context
    user_parts: list[str] = []

    if context_chunks:
        # Assemble reference material up to character budget
        assembled = []
        cur_chars = 0
        for i, c in enumerate(context_chunks, start=1):
            chunk_clean = c.strip()
            entry = f"[Passage {i}]\n{chunk_clean}"
            if cur_chars + len(entry) > max_context_chars:
                break
            assembled.append(entry)
            cur_chars += len(entry) + 2

        combined_context = "\n\n".join(assembled)

        source_label = "Student's Uploaded Document" if source_type == "DOCUMENT" else "NCERT Curriculum (Classes 6–12)"
        citation_info = "\n".join([f"- {cit}" for cit in (citations or [])])

        user_parts.append(
            f"=== VERIFIED REFERENCE MATERIAL ({source_label.upper()}) ===\n"
            f"{combined_context}\n"
            f"=== END REFERENCE MATERIAL ==="
        )
        if citation_info:
            user_parts.append(f"Available Source Citations:\n{citation_info}")

        user_parts.append(
            "Instructions:\n"
            f"1. Explain the answer to the student's question specifically adapted for {profile.display_title}.\n"
            "2. Ground every single fact in the Verified Reference Material above.\n"
            "3. If the reference material does not contain the answer, explicitly state that sufficient "
            "information is not available.\n"
            "4. At the very end of your response, list the exact Source Citation."
        )

    user_parts.append(f"Student Question: {question}")
    user_parts.append(f"Deliver your explanation now in {profile.display_title.upper()}:")

    user_content = "\n\n".join(user_parts)
    prompt += f"<|user|>\n{user_content}</s>\n<|assistant|>\n"
    return prompt


def build_document_prompt(
    question: str,
    mode: str | LearningMode = LearningMode.BEGINNER,
    context_chunks: list[str] | None = None,
    filename: str = "Uploaded Document",
    citations: list[str] | None = None,
    history: list[dict] | None = None,
    max_context_chars: int = 2400,
) -> str:
    """
    Construct a strict document-grounded prompt adhering to TinyLlama template.
    Strictly prohibits external knowledge, physics analogies, or unverified facts.
    """
    mode_str = mode.value if isinstance(mode, LearningMode) else str(mode).lower().strip()
    if mode_str not in ("beginner", "intermediate", "advanced", "eli10"):
        mode_str = "beginner"

    mode_guidelines = {
        "beginner": "Explain the document's concepts in simple, accessible language with clean bullet points. Define technical terms using only the text. Do not invent external analogies.",
        "intermediate": "Provide a well-structured, coherent explanation using the document's standard terminology, organized with clear headings.",
        "advanced": "Explain technical details, methodology, algorithms, and mechanisms strictly as documented in the text without hand-waving.",
        "eli10": "Explain clearly in simple, easy-to-understand terms. Never invent unrelated examples or change the document's meaning."
    }

    system_msg = (
        f"You are VidyaMantra, answering questions about a specific uploaded document: '{filename}'.\n"
        "Use ONLY the supplied document context. Explain the content clearly and naturally.\n"
        "Do NOT introduce facts, outside examples, unrelated analogies (such as toy cars or physical laws), assumptions, or technical explanations that are not supported by the document.\n"
        f"Active Learning Mode: {mode_str.upper()}.\n"
        f"Pedagogical Instruction: {mode_guidelines.get(mode_str, '')}\n"
        "STRICT ABSTENTION: If the answer is not present in the supplied context, explicitly say: "
        "'I couldn't find sufficient information about this question in your uploaded document. Try asking about another section or uploading the relevant material.'"
    )

    prompt = f"<|system|>\n{system_msg}</s>\n"

    if history:
        for turn in history[-4:]:
            sender = turn.get("sender", "user")
            txt = turn.get("text", "").strip()
            if sender == "user":
                prompt += f"<|user|>\n{txt}</s>\n"
            elif sender == "assistant":
                prompt += f"<|assistant|>\n{txt}</s>\n"

    user_parts: list[str] = []
    if context_chunks:
        assembled = []
        cur_chars = 0
        for i, c in enumerate(context_chunks, start=1):
            chunk_clean = c.strip()
            entry = f"[Passage {i}]\n{chunk_clean}"
            if cur_chars + len(entry) > max_context_chars:
                break
            assembled.append(entry)
            cur_chars += len(entry) + 2

        combined_context = "\n\n".join(assembled)
        user_parts.append(
            f"=== VERIFIED DOCUMENT CONTEXT ({filename}) ===\n"
            f"{combined_context}\n"
            f"=== END DOCUMENT CONTEXT ==="
        )

    user_parts.append(f"Student Question: {question}")
    user_parts.append(f"Answer according to {mode_str.upper()} mode, strictly using only the document context above:")

    user_content = "\n\n".join(user_parts)
    prompt += f"<|user|>\n{user_content}</s>\n<|assistant|>\n"
    return prompt


def build_conversational_prompt(
    question: str,
    history: list[dict] | None = None,
) -> str:
    """
    Construct a natural first-person conversational prompt using VidyaMantra's
    core identity and recent dialogue history without retrieval injection.
    """
    system_msg = (
        f"{VIDYAMANTRA_IDENTITY}\n"
        "You are chatting 1-on-1 with a student. Speak warmly, naturally, and directly in first person ('I', 'I'm VidyaMantra'). "
        "Keep casual conversational replies concise (1 to 3 complete sentences). "
        "Maintain context from earlier messages, never invent fake website URLs, and never repeat an introduction already given in this conversation."
    )
    prompt = f"<|system|>\n{system_msg}</s>\n"
    if history:
        for turn in history[-6:]:
            sender = turn.get("sender", "user")
            txt = turn.get("text", "").strip()
            if not txt:
                continue
            if sender == "user":
                prompt += f"<|user|>\n{txt}</s>\n"
            elif sender == "assistant":
                prompt += f"<|assistant|>\n{txt}</s>\n"
    prompt += f"<|user|>\n{question.strip()}</s>\n<|assistant|>\n"
    return prompt


def build_web_research_prompt(
    question: str,
    mode: str | LearningMode = LearningMode.BEGINNER,
    evidence_text: str = "",
    citations: list[str] | None = None,
    history: list[dict] | None = None,
) -> str:
    """
    Construct a web-evidence-grounded educational prompt adapted to the student's mode.
    Strictly instructs the model never to invent specifications, release dates, or prices.
    """
    if isinstance(mode, str):
        try:
            mode_enum = LearningMode(mode.lower().strip())
        except ValueError:
            mode_enum = LearningMode.BEGINNER
    else:
        mode_enum = mode
    profile = MODE_PROFILES[mode_enum]

    system_msg = (
        f"{VIDYAMANTRA_IDENTITY}\n"
        f"Active Learning Mode: {profile.display_title.upper()}.\n"
        f"Pedagogical Guidelines:\n{profile.pedagogy_instructions}\n"
        "EVIDENCE RULE: Use ONLY the verified Web Research Evidence supplied below. "
        "Never invent specifications, release dates, prices, or URLs not present in the evidence. "
        "If an expected detail cannot be verified from the evidence, state that explicitly."
    )
    prompt = f"<|system|>\n{system_msg}</s>\n"
    if history:
        for turn in history[-4:]:
            sender = turn.get("sender", "user")
            txt = turn.get("text", "").strip()
            if sender == "user" and txt:
                prompt += f"<|user|>\n{txt}</s>\n"
            elif sender == "assistant" and txt:
                prompt += f"<|assistant|>\n{txt}</s>\n"

    cit_lines = "\n".join(f"- {c}" for c in (citations or []))
    user_content = (
        f"=== VERIFIED WEB RESEARCH EVIDENCE ===\n{evidence_text}\n=== END EVIDENCE ===\n\n"
        + (f"Source Citations:\n{cit_lines}\n\n" if cit_lines else "")
        + f"Student Question: {question}\n"
        + f"Explain the verified findings clearly in {profile.display_title.upper()}:"
    )
    prompt += f"<|user|>\n{user_content}</s>\n<|assistant|>\n"
    return prompt
