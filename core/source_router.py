"""
=============================================================
VidyaMantra — core/source_router.py
=============================================================
Compatibility wrapper re-exporting the centralized intelligent
router from backend/core/intelligent_router.py so all modules
share a single source of truth with zero duplicated routing.
=============================================================
"""

from backend.core.intelligent_router import (
    IntelligentKnowledgeRouter,
    KnowledgeSourceRouter,
    SourceType,
    RoutingDecision,
    get_intelligent_router,
    get_source_router,
)

__all__ = [
    "IntelligentKnowledgeRouter",
    "KnowledgeSourceRouter",
    "SourceType",
    "RoutingDecision",
    "get_intelligent_router",
    "get_source_router",
]
