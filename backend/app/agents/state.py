"""Graph state and dependency container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from sqlalchemy.orm import Session

from app.db.models import AssistantSettings
from app.providers.embeddings import EmbeddingProvider
from app.providers.llm import LLMProvider
from app.rag.types import Citation, RetrievalConfig, RetrievedChunk

Intent = Literal[
    "question", "smalltalk", "needs_clarification", "out_of_scope", "human_request", "sensitive"
]
ResponseType = Literal["answer", "clarification", "no_answer", "escalation", "smalltalk", "out_of_scope"]


class AgentState(TypedDict, total=False):
    # inputs
    user_query: str
    conversation_id: str
    conversation_history: list[dict[str, str]]  # [{"role": "user"|"assistant", "content": ...}]
    failed_attempts: int  # unsuccessful bot attempts so far in this conversation
    escalation_offered: bool
    # classification
    classified_intent: Intent
    intent_reason: str
    standalone_query: str
    clarifying_question: str | None
    sub_queries: list[str]
    # retrieval
    retrieved_chunks: list[RetrievedChunk]
    retrieval_diagnostics: dict[str, Any]
    relevance_results: dict[str, Any]
    # generation / validation
    generated_answer: str
    draft_claims: list[dict[str, Any]]
    draft_gap: str | None
    generation_attempts: int
    validation_feedback: list[str] | None
    gap_offered: bool  # the answer ended by saying something is not specified and offering a human
    draft_flags: dict[str, Any]
    validation: dict[str, Any]
    citations: list[Citation]
    confidence_indicators: dict[str, Any]
    # decision
    escalation_required: bool
    escalation_reason: str | None
    escalation_code: str | None
    response_type: ResponseType
    final_response: str
    # accounting
    token_usage: dict[str, int]
    usage_reported: bool
    trace: list[str]


@dataclass
class AgentDeps:
    db: Session
    llm: LLMProvider
    embedder: EmbeddingProvider
    settings: AssistantSettings
    retrieval_config: RetrievalConfig
    document_ids: list | None = None  # restrict retrieval to these documents (evaluation); None = all
