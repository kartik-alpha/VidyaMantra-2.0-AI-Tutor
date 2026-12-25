"""
=============================================================
VidyaMantra — rag/web_search.py
=============================================================
Compatibility wrapper re-exporting the canonical web research
service from backend/services/web_research.py so all existing
imports work with zero duplicated logic.
=============================================================
"""

from backend.services.web_research import (
    WebResearchService,
    WebSearchService,
    WebSearchResult,
    WebSearchResponse,
    get_web_research_service,
    get_web_search_service,
)

__all__ = [
    "WebResearchService",
    "WebSearchService",
    "WebSearchResult",
    "WebSearchResponse",
    "get_web_research_service",
    "get_web_search_service",
]
