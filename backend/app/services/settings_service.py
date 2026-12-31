"""Business/assistant configuration (single row) and effective retrieval settings."""

from __future__ import annotations

import logging

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import AssistantSettings
from app.rag.diagnostics import retrieval_budget_warnings
from app.rag.types import RetrievalConfig

logger = logging.getLogger(__name__)
_WARNED: set[str] = set()

DEFAULTS = {
    "assistant_name": "SupportPilot Assistant",
    "business_name": "Your Business",
    "business_description": "",
    "system_instructions": "",
    "welcome_message": "Hi! I can answer questions using our company documents. How can I help?",
    "language": "English",
    "escalation_message": (
        "I've passed this conversation to our support team. A human representative will review it "
        "and reply here."
    ),
    "no_answer_message": (
        "I couldn't find a reliable answer to that in our documents. "
        "Would you like me to connect you with a human support representative?"
    ),
    "escalation_keywords": [],
    "max_failed_attempts": 2,
}


def env_retrieval_defaults() -> RetrievalConfig:
    s = get_settings()
    return RetrievalConfig(
        vector_candidates=s.retrieval_vector_candidates,
        keyword_candidates=s.retrieval_keyword_candidates,
        final_context_size=s.retrieval_final_context_size,
        similarity_threshold=s.retrieval_similarity_threshold,
        rerank_enabled=s.retrieval_rerank_enabled,
        reranker=s.retrieval_reranker,
        max_context_tokens=s.retrieval_max_context_tokens,
        rrf_k=s.retrieval_rrf_k,
        rerank_pool=s.retrieval_rerank_pool,
        rerank_admit_score=s.retrieval_rerank_admit_score,
    )


def get_assistant_settings(db: Session) -> AssistantSettings:
    row = db.get(AssistantSettings, 1)
    if row is None:
        # Two requests arriving together on a fresh database both see "no row". The loser's insert fails on the
        # primary key; a savepoint undoes just that insert (not the caller's pending work) and it reads the winner's row.
        try:
            with db.begin_nested():
                db.add(AssistantSettings(id=1, retrieval={}, **DEFAULTS))
            db.commit()
        except IntegrityError:
            pass
        row = db.get(AssistantSettings, 1)
    return row


def get_retrieval_config(row: AssistantSettings) -> RetrievalConfig:
    """Env defaults overlaid with the admin's saved overrides."""
    merged = env_retrieval_defaults().model_dump()
    merged.update({k: v for k, v in (row.retrieval or {}).items() if k in merged})
    cfg = RetrievalConfig(**merged)
    for warning in retrieval_budget_warnings(cfg, get_settings().chunk_size_tokens):
        if warning not in _WARNED:  # once per process, not on every question
            _WARNED.add(warning)
            logger.warning("Retrieval settings: %s", warning)
    return cfg
