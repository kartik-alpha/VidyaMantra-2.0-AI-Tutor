"""
=============================================================
VidyaMantra — backend/core/intelligent_router.py
=============================================================
Centralized Intelligent Knowledge Source Router.

Strict Priority Enforcement:
  0. Pending Out-of-Syllabus Web Research Confirmation
     - Accepts button clicks or natural 'yes'/'no' replies.
     - Preserves original pending question cleanly across turns.
  A. Active Uploaded Document (PDF / PPT / PPTX)
     - Uses ONLY the active document as factual source.
     - Prohibits NCERT, web search, and external knowledge.
  D. Normal Conversation (Greetings, identity, thanks, meta)
     - Uses configured LLM / conversational flow without retrieval.
  B. NCERT Curriculum Questions (Classes 6–12)
     - Science, Physics, Chemistry, Biology, History, Geography,
       Political Science/Civics, Economics, Sociology, Psychology,
       Accountancy, Business Studies, and school Mathematics.
  C. Out-of-Syllabus Questions
     - Shows conversational confirmation first:
       [Yes, Research It] [No, Stay with NCERT]
     - On confirmation, routes original query to Web Research.
=============================================================
"""

from __future__ import annotations
import re
from enum import Enum
from dataclasses import dataclass, field
from typing import Callable

from utils.helpers import logger


class SourceType(str, Enum):
    DOCUMENT = "DOCUMENT"
    NCERT = "NCERT"
    AWAITING_RESEARCH = "AWAITING_RESEARCH"
    WEB_SEARCH = "WEB_SEARCH"
    CONVERSATIONAL = "CONVERSATIONAL"
    GENERAL = "GENERAL"


@dataclass
class RoutingDecision:
    """Detailed routing decision enforcing strict knowledge source isolation."""
    source_type: SourceType
    display_source: str
    active_document: str | None = None
    doc_type: str | None = None
    allow_doc_search: bool = False
    allow_ncert_search: bool = False
    allow_web_search: bool = False
    allow_general_fallback: bool = False
    requires_confirmation: bool = False
    pending_question: str | None = None
    resolved_query: str | None = None
    confirmed_web_research: bool = False
    research_declined: bool = False
    clear_pending_research: bool = False
    confirmation_options: list[dict] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "source_type": self.source_type.value,
            "display_source": self.display_source,
            "active_document": self.active_document,
            "doc_type": self.doc_type,
            "allow_doc_search": self.allow_doc_search,
            "allow_ncert_search": self.allow_ncert_search,
            "allow_web_search": self.allow_web_search,
            "allow_general_fallback": self.allow_general_fallback,
            "requires_confirmation": self.requires_confirmation,
            "pending_question": self.pending_question,
            "resolved_query": self.resolved_query,
            "confirmed_web_research": self.confirmed_web_research,
            "research_declined": self.research_declined,
            "clear_pending_research": self.clear_pending_research,
            "confirmation_options": self.confirmation_options,
            "reason": self.reason,
        }


# Confirm / Decline phrases for pending out-of-syllabus research
_AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok|okay|please|yes\s+please|go\s+ahead|"
    r"research\s+it|yes\s*,?\s*research\s+it|do\s+it|search\s+it|proceed|confirm)\s*[.!]?\s*$",
    re.IGNORECASE,
)

_NEGATIVE_RE = re.compile(
    r"^\s*(?:no|nope|nah|no\s+thanks|no\s+thank\s+you|cancel|skip|never\s*mind|"
    r"stay\s+with\s+ncert|no\s*,?\s*stay\s+with\s+ncert|don'?t|stop)\s*[.!]?\s*$",
    re.IGNORECASE,
)

# Exact pure social greetings (allowed gracefully even if doc was left selected)
_PURE_SOCIAL_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|hola|namaste|greetings|good\s+(?:morning|afternoon|evening|night)|"
    r"thank\s+you(?:\s+(?:so\s+much|very\s+much))?|thanks(?:\s+a\s+lot)?|thx|bye|goodbye|see\s+you)\s*[.!]?\s*$",
    re.IGNORECASE,
)

# Normal conversational messages (when no document is active)
_CONVERSATIONAL_PATTERNS = [
    r"^\s*(?:hi+|hello+|hey+|hii+|hola|namaste|greetings)\b[!.?, ]*$",
    r"^\s*(?:hi|hello|hey)\s+(?:there|vidyamantra|buddy|tutor)\b",
    r"^\s*(?:hi+|hello+|hey+|hii+|hola|namaste|greetings)[,!\s]*(?:how\s+are\s+you|how(?:\'?s|\s+is)\s+it\s+going|what(?:\'?s|\s+is)\s+up|good\s+(?:morning|afternoon|evening|day))\b",
    r"^\s*how\s+are\s+you(?:\s+doing)?\b",
    r"^\s*(?:who\s+are\s+you|what\s+are\s+you|introduce\s+yourself|tell\s+me\s+about\s+yourself)\b",
    r"^\s*what(?:\'?s|\s+is)\s+your\s+name\b",
    r"^\s*(?:what\s+do\s+you\s+do|what\s+can\s+you\s+do|how\s+can\s+you\s+help(?:\s+me)?|what\s+are\s+your\s+capabilities)\b",
    r"^\s*how\s+do\s+you\s+work\b",
    r"^\s*(?:good\s+(?:morning|afternoon|evening|day|night))\b",
    r"^\s*(?:thank\s+you|thanks|thx|ty|appreciate\s+it|that\s+helped)\b",
    r"^\s*(?:bye|goodbye|see\s+ya|see\s+you|farewell)\b",
    r"^\s*(?:ok|okay|cool|nice|awesome|great|got\s+it|makes\s+sense|understood|i\s+see|alright)\b",
    r"^\s*(?:i(?:\'?m|\s+am)\s+ready(?:\s+to\s+learn)?|let(?:\'?s|\s+us)\s+(?:start|begin|learn)|help\s+me\s+study)\b",
    r"\b(?:how\s+(?:should|do|can)\s+we\s+(?:start|begin)|where\s+should\s+(?:i|we)\s+start|what\s+should\s+(?:i|we)\s+(?:study|learn))\b",
    r"^\s*(?:nice\s+to\s+meet\s+you|pleased\s+to\s+meet\s+you|sounds\s+(?:good|great))\b",
]

# Strongly out-of-syllabus commercial / modern tech / current-event topics
_OUT_OF_SYLLABUS_PATTERNS = [
    r"\b(?:iphone|ipad|macbook|airpods|apple\s+watch|apple\s+park|apple\s+a\d+|samsung|galaxy\s+s\d+|pixel\s+\d+|oneplus|xiaomi)\b",
    r"\b(?:playstation|ps5|ps6|xbox|nintendo|switch\s+2|rtx\s*\d+|nvidia|amd\s+ryzen|intel\s+core)\b",
    r"\b(?:chatgpt|gpt-?\d|openai|gemini|claude|copilot|midjourney|sora|deepseek|llama\s*\d)\b",
    r"\b(?:spacex|starlink|tesla\s+cybertruck|bitcoin|ethereum|cryptocurrency|blockchain|nft|metaverse)\b",
    r"\b(?:instagram|tiktok|snapchat|whatsapp|youtube|netflix|spotify|uber|zomato|swiggy)\b",
    r"\b(?:kubernetes|docker|react\.?js|next\.?js|fastapi|django|flask|pytorch|tensorflow|langchain)\b",
    r"\b(?:ipl|fifa|world\s+cup|olympics|champions\s+league|premier\s+league|oscar|grammy|box\s+office)\b",
    r"\b(?:release\s+date|specs|specifications|price\s+in|launch\s+date|stock\s+price|share\s+price|weather\s+(?:in|today))\b",
    r"\b(?:latest|newest|upcoming|rumor|rumour|leaked|2025|2026|2027)\b",
    r"\b(?:narendra\s+modi|droupadi\s+murmu|rahul\s+gandhi|amit\s+shah|elon\s+musk|sundar\s+pichai|"
    r"satya\s+nadella|sam\s+altman|tim\s+cook|donald\s+trump|joe\s+biden|virat\s+kohli|lionel\s+messi)\b",
    r"\bwho\s+is\s+the\s+(?:current|present)\s+(?:president|prime\s+minister|chief\s+minister|ceo|governor|captain)\b",
    r"\bwho\s+won\s+the\b",
]

# NCERT Classes 6-12 curriculum domain patterns
_NCERT_CURRICULUM_PATTERNS = [
    r"\b(?:ncert|cbse|class\s*(?:[6-9]|1[0-2])|grade\s*(?:[6-9]|1[0-2]))\b",
    # History & Civics / Social Studies
    r"\b(?:dandi\s+march|salt\s+(?:march|satyagraha|tax)|french\s+revolution|russian\s+revolution|industrial\s+revolution|"
    r"jallianwala\s+bagh|non-?cooperation|civil\s+disobedience|quit\s+india|sepoy\s+mutiny|revolt\s+of\s+1857|"
    r"indian\s+(?:independence|national\s+movement|constitution)|constitution\s+of\s+india|fundamental\s+rights|"
    r"preamble|democracy|parliament|judiciary|federalism|secularism|mahatma\s+gandhi|subhas\s+chandra|"
    r"bhagat\s+singh|ambedkar|harappa|indus\s+valley|maurya|ashoka|gupta\s+empire|mughal|akbar|"
    r"bastille|estates?\s+general|jacobin|napoleon|treaty\s+of\s+versailles|world\s+war|cold\s+war|"
    r"nazism|hitler|colonialism|nationalism|swadeshi|khilafat)\b",
    # Physics
    r"\b(?:newton(?:\'?s)?\s+(?:laws?|first|second|third|universal)|laws?\s+of\s+motion|inertia|momentum|"
    r"gravitation|gravity|free\s+fall|kepler|archimedes|buoyancy|pascal|bernoulli|thermodynamics|"
    r"work\s+and\s+energy|kinetic\s+energy|potential\s+energy|conservation\s+of|friction|pressure|"
    r"ohm(?:\'?s)?\s+law|electric(?:ity|\s+current|\s+circuit)|magnetic\s+field|electromagnetic|"
    r"refraction|reflection|concave|convex|snell(?:\'?s)?\s+law|prism|dispersion|sound\s+wave|doppler)\b",
    # Chemistry
    r"\b(?:chemical\s+reaction|chemical\s+equation|acids?\s+and\s+bases?|neutrali[sz]ation|ph\s+scale|"
    r"litmus|metals?\s+and\s+non-?metals?|carbon\s+and\s+its\s+compounds|covalent|ionic\s+bond|"
    r"periodic\s+table|mendeleev|atomic\s+structure|bohr|rutherford|dalton|isotope|valency|mole\s+concept|"
    r"oxidation|reduction|redox|electrolysis|separation\s+of\s+(?:mixtures?|substances?)|sieving|winnowing|"
    r"sedimentation|decantation|filtration|evaporation|crystallization|distillation|homogeneous|heterogeneous)\b",
    # Biology
    r"\b(?:photosynthesis|chlorophyll|chloroplast|stomata|transpiration|respiration|glycolysis|krebs|"
    r"digestive\s+system|digestion|enzyme|amylase|pepsin|circulatory\s+system|heart|hemoglobin|"
    r"nervous\s+system|neuron|reflex\s+arc|endocrine|hormone|excretory|nephron|kidney|"
    r"cell\s+(?:organelles?|membrane|wall|division)|mitochondria|ribosome|mitosis|meiosis|"
    r"dna|rna|mendel|heredity|evolution|darwin|ecosystem|food\s+chain|biodiversity|trophic)\b",
    # Mathematics (NCERT School Syllabus)
    r"\b(?:trigonometry|trigonometric|sine|cosine|tangent|pythagoras|pythagorean|quadratic\s+equation|"
    r"polynomial|linear\s+equation|arithmetic\s+progression|geometric\s+progression|coordinate\s+geometry|"
    r"euclid|theorem|congruent|similar\s+triangles|mensuration|surface\s+area|volume\s+of|"
    r"probability|statistics|mean\s*,?\s*median|matrices|determinant|calculus|derivative|integral|logarithm)\b",
    # Geography, Economics, Commerce, Psychology
    r"\b(?:monsoon|plate\s+tectonics|earth\s+layers|lithosphere|atmosphere|hydrosphere|biosphere|"
    r"soil\s+erosion|cropping\s+pattern|rabi|kharif|watershed|latitude|longitude|"
    r"gdp|gross\s+domestic\s+product|inflation|monetary\s+policy|fiscal\s+policy|rbi|reserve\s+bank|"
    r"demand\s+and\s+supply|elasticity|balance\s+sheet|double\s+entry|journal\s+entry|trial\s+balance|"
    r"accounting\s+equation|depreciation|management\s+principles|fayol|maslow|cognitive\s+development|piaget)\b",
]


class IntelligentKnowledgeRouter:
    """
    Centralized intent and knowledge-source router implementing VidyaMantra's
    strict 4-route priority hierarchy (Document -> Pending Research -> Conversation -> NCERT / Out-of-Syllabus).
    """

    def __init__(self, ncert_probe_fn: Callable[[str], bool] | None = None):
        self.ncert_probe_fn = ncert_probe_fn

    def route(
        self,
        query: str,
        active_document: str | None = None,
        doc_type: str | None = None,
        history: list[dict] | None = None,
        pending_research: dict | None = None,
        research_action: str | None = None,
        confirm_out_of_syllabus: bool = True,
        allow_general_fallback: bool = False,
    ) -> RoutingDecision:
        query_clean = (query or "").strip()
        if not query_clean:
            return RoutingDecision(
                source_type=SourceType.CONVERSATIONAL,
                display_source="General Conversation",
                reason="Empty query routed safely to conversation.",
            )

        # ── 0. PENDING OUT-OF-SYLLABUS RESEARCH CONFIRMATION ──
        if pending_research and pending_research.get("question"):
            pending_q = str(pending_research["question"]).strip()
            action_norm = (research_action or "").strip().lower()

            if action_norm == "confirm" or _AFFIRMATIVE_RE.match(query_clean):
                decision = RoutingDecision(
                    source_type=SourceType.WEB_SEARCH,
                    display_source="Web Research",
                    allow_web_search=True,
                    resolved_query=pending_q,
                    confirmed_web_research=True,
                    clear_pending_research=True,
                    reason=f"Student confirmed web research for pending out-of-syllabus query: '{pending_q}'.",
                )
                logger.info(f"[IntelligentRouter] {decision.reason}")
                return decision

            if action_norm == "decline" or _NEGATIVE_RE.match(query_clean):
                decision = RoutingDecision(
                    source_type=SourceType.CONVERSATIONAL,
                    display_source="General Conversation",
                    research_declined=True,
                    clear_pending_research=True,
                    reason="Student declined web research; returning to normal learning conversation.",
                )
                logger.info(f"[IntelligentRouter] {decision.reason}")
                return decision

        clear_stale_pending = bool(pending_research)

        # ── 1. ROUTE A: ACTIVE UPLOADED DOCUMENT ──
        if active_document and active_document.strip():
            doc_name = active_document.strip()
            detected_type = doc_type or ("pptx" if doc_name.lower().endswith((".ppt", ".pptx")) else "pdf")

            # Allow pure social greetings/thanks gracefully without breaking active doc state
            if _PURE_SOCIAL_RE.match(query_clean):
                decision = RoutingDecision(
                    source_type=SourceType.CONVERSATIONAL,
                    display_source="General Conversation",
                    active_document=doc_name,
                    doc_type=detected_type,
                    clear_pending_research=clear_stale_pending,
                    reason="Pure social greeting/thanks handled conversationally while keeping active document attached.",
                )
                logger.info(f"[IntelligentRouter] {decision.reason}")
                return decision

            decision = RoutingDecision(
                source_type=SourceType.DOCUMENT,
                display_source=f"Uploaded Document: {doc_name}",
                active_document=doc_name,
                doc_type=detected_type,
                allow_doc_search=True,
                allow_ncert_search=False,
                allow_web_search=False,
                allow_general_fallback=False,
                clear_pending_research=clear_stale_pending,
                reason=(
                    f"Active document '{doc_name}' is engaged. Strict document isolation enforced: "
                    f"NCERT retrieval and web search prohibited."
                ),
            )
            logger.info(f"[IntelligentRouter] {decision.reason}")
            return decision

        # ── 2. ROUTE D: NORMAL CONVERSATION ──
        q_lower = query_clean.lower()
        for pattern in _CONVERSATIONAL_PATTERNS:
            if re.search(pattern, q_lower):
                decision = RoutingDecision(
                    source_type=SourceType.CONVERSATIONAL,
                    display_source="General Conversation",
                    clear_pending_research=clear_stale_pending,
                    reason="Conversational greeting, identity, thanks, or social message detected.",
                )
                logger.info(f"[IntelligentRouter] {decision.reason}")
                return decision

        # Check explicit web research command ("research ...", "search the web for ...")
        if re.match(r"^\s*(?:please\s+)?(?:research|web\s*search|search\s+(?:the\s+)?web\s+for|look\s+up\s+online)\s+", q_lower):
            stripped = re.sub(
                r"^\s*(?:please\s+)?(?:research|web\s*search|search\s+(?:the\s+)?web\s+for|look\s+up\s+online)\s+",
                "",
                query_clean,
                flags=re.IGNORECASE,
            ).strip()
            decision = RoutingDecision(
                source_type=SourceType.WEB_SEARCH,
                display_source="Web Research",
                allow_web_search=True,
                resolved_query=stripped or query_clean,
                confirmed_web_research=True,
                clear_pending_research=clear_stale_pending,
                reason="Explicit web research request detected.",
            )
            logger.info(f"[IntelligentRouter] {decision.reason}")
            return decision

        # ── 3. ROUTE C CHECK: EXPLICIT OUT-OF-SYLLABUS PATTERNS ──
        is_explicit_out_of_syllabus = any(re.search(pat, q_lower) for pat in _OUT_OF_SYLLABUS_PATTERNS)
        is_explicit_ncert = any(re.search(pat, q_lower) for pat in _NCERT_CURRICULUM_PATTERNS)

        if is_explicit_out_of_syllabus and not is_explicit_ncert:
            if confirm_out_of_syllabus:
                decision = RoutingDecision(
                    source_type=SourceType.AWAITING_RESEARCH,
                    display_source="Awaiting Research Confirmation",
                    requires_confirmation=True,
                    pending_question=query_clean,
                    clear_pending_research=False,
                    confirmation_options=[
                        {"label": "Yes, Research It", "action": "confirm", "value": "yes"},
                        {"label": "No, Stay with NCERT", "action": "decline", "value": "no"},
                    ],
                    reason=f"Out-of-syllabus query '{query_clean}' requires student confirmation before web research.",
                )
            else:
                decision = RoutingDecision(
                    source_type=SourceType.WEB_SEARCH,
                    display_source="Web Research",
                    allow_web_search=True,
                    resolved_query=query_clean,
                    confirmed_web_research=True,
                    clear_pending_research=clear_stale_pending,
                    reason="Out-of-syllabus query routed directly to Web Research (confirmation bypassed).",
                )
            logger.info(f"[IntelligentRouter] {decision.reason}")
            return decision

        # ── 4. FOLLOW-UP CONTEXT CHECK WITH PREVIOUS TURN ──
        # Short conversational follow-ups after a CONVERSATIONAL turn remain conversational;
        # short academic follow-ups after NCERT/WEB follow the previous turn's domain.
        last_source_type = self._infer_previous_source(history)
        is_short_ambiguous = len(query_clean.split()) <= 10 and not is_explicit_ncert
        if is_short_ambiguous and last_source_type == "CONVERSATIONAL" and not self._looks_like_topic_question(q_lower):
            decision = RoutingDecision(
                source_type=SourceType.CONVERSATIONAL,
                display_source="General Conversation",
                clear_pending_research=clear_stale_pending,
                reason="Conversational follow-up following general dialogue.",
            )
            logger.info(f"[IntelligentRouter] {decision.reason}")
            return decision

        if is_short_ambiguous and last_source_type == "WEB_SEARCH" and not confirm_out_of_syllabus:
            decision = RoutingDecision(
                source_type=SourceType.WEB_SEARCH,
                display_source="Web Research",
                allow_web_search=True,
                resolved_query=query_clean,
                confirmed_web_research=True,
                clear_pending_research=clear_stale_pending,
                reason="Follow-up to active web research topic.",
            )
            logger.info(f"[IntelligentRouter] {decision.reason}")
            return decision

        # ── 5. ROUTE B vs ROUTE C: NCERT SYLLABUS EVALUATION ──
        if is_explicit_ncert:
            decision = RoutingDecision(
                source_type=SourceType.NCERT,
                display_source="NCERT Knowledge",
                allow_ncert_search=True,
                allow_general_fallback=allow_general_fallback,
                clear_pending_research=clear_stale_pending,
                reason="NCERT academic curriculum question detected. Routing to NCERT Classes 6–12 engine.",
            )
            logger.info(f"[IntelligentRouter] {decision.reason}")
            return decision

        # Optional semantic probe against NCERT corpus when query doesn't match explicit regexes
        if self.ncert_probe_fn is not None:
            has_ncert_match = False
            try:
                has_ncert_match = bool(self.ncert_probe_fn(query_clean))
            except Exception as e:
                logger.warning(f"[IntelligentRouter] NCERT probe error: {e}")

            if not has_ncert_match:
                # Looks outside NCERT syllabus -> Route C confirmation or direct Web
                if confirm_out_of_syllabus:
                    decision = RoutingDecision(
                        source_type=SourceType.AWAITING_RESEARCH,
                        display_source="Awaiting Research Confirmation",
                        requires_confirmation=True,
                        pending_question=query_clean,
                        confirmation_options=[
                            {"label": "Yes, Research It", "action": "confirm", "value": "yes"},
                            {"label": "No, Stay with NCERT", "action": "decline", "value": "no"},
                        ],
                        reason=f"Query '{query_clean}' did not match NCERT curriculum; requesting research confirmation.",
                    )
                else:
                    decision = RoutingDecision(
                        source_type=SourceType.WEB_SEARCH,
                        display_source="Web Research",
                        allow_web_search=True,
                        resolved_query=query_clean,
                        confirmed_web_research=True,
                        clear_pending_research=clear_stale_pending,
                        reason="Query outside NCERT syllabus; routing to Web Research.",
                    )
                logger.info(f"[IntelligentRouter] {decision.reason}")
                return decision

        # Default academic fallback -> Route B (NCERT)
        decision = RoutingDecision(
            source_type=SourceType.NCERT,
            display_source="NCERT Knowledge",
            allow_ncert_search=True,
            allow_general_fallback=allow_general_fallback,
            clear_pending_research=clear_stale_pending,
            reason="Routing academic query to NCERT Classes 6–12 knowledge base.",
        )
        logger.info(f"[IntelligentRouter] {decision.reason}")
        return decision

    @staticmethod
    def _infer_previous_source(history: list[dict] | None) -> str | None:
        if not history:
            return None
        for turn in reversed(history):
            if turn.get("sender") == "assistant":
                detail = str(turn.get("hallucination_detail", "") or turn.get("source_type", "")).upper()
                if "WEB" in detail:
                    return "WEB_SEARCH"
                if "NCERT" in detail:
                    return "NCERT"
                if "DOCUMENT" in detail:
                    return "DOCUMENT"
                if "CONVERSATION" in detail or "GREETING" in detail:
                    return "CONVERSATIONAL"
                return None
        return None

    @staticmethod
    def _looks_like_topic_question(q_lower: str) -> bool:
        return bool(
            re.search(
                r"\b(explain|define|what\s+is|what\s+are|what\s+was|who\s+was|who\s+is|"
                r"describe|calculate|solve|compare|difference\s+between|formula|law\s+of)\b",
                q_lower,
            )
        )


_router_instance: IntelligentKnowledgeRouter | None = None


def get_intelligent_router(ncert_probe_fn: Callable[[str], bool] | None = None) -> IntelligentKnowledgeRouter:
    """Singleton getter for IntelligentKnowledgeRouter."""
    global _router_instance
    if _router_instance is None:
        _router_instance = IntelligentKnowledgeRouter(ncert_probe_fn=ncert_probe_fn)
    elif ncert_probe_fn is not None and _router_instance.ncert_probe_fn is None:
        _router_instance.ncert_probe_fn = ncert_probe_fn
    return _router_instance


# Backwards-compatible aliases
KnowledgeSourceRouter = IntelligentKnowledgeRouter
get_source_router = get_intelligent_router
