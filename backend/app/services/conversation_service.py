"""Persistent conversations and the bridge to the agent graph."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.agents.graph import run_agent
from app.agents.state import AgentDeps
from app.core.utils import like_pattern
from app.core.exceptions import ConflictError, NotFoundError, RateLimitError
from app.db.models import Conversation, ConversationStatus, Message, MessageRole
from app.providers.embeddings import get_embedder
from app.providers.llm import ThrottledLLM, get_chat_llm
from app.services import escalation_service
from app.services.settings_service import get_assistant_settings, get_retrieval_config

HISTORY_FETCH_LIMIT = 30  # raw messages loaded; agents.context.trim_history trims further


@dataclass
class ChatResult:
    conversation: Conversation
    customer_message: Message
    assistant_message: Message | None
    response_type: str
    escalated: bool


def create_conversation(db: Session, customer_id: str | None = None) -> Conversation:
    conv = Conversation(customer_id=(customer_id or None) and customer_id.strip()[:128])
    db.add(conv)
    db.commit()
    return conv


def get_conversation(db: Session, conversation_id: uuid.UUID, *, lock: bool = False) -> Conversation:
    stmt = (
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .options(selectinload(Conversation.messages), selectinload(Conversation.escalations))
    )
    if lock:
        # Serialises concurrent messages of ONE conversation (failure counter, single escalation).
        # Other conversations are unaffected.
        stmt = stmt.with_for_update(of=Conversation)
    conv = db.scalar(stmt)
    if conv is None:
        raise NotFoundError("Conversation not found.")
    return conv


def list_conversations(
    db: Session,
    q: str | None = None,
    status: str | None = None,
    customer_id: str | None = None,
    unanswered: bool | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[Conversation], int]:
    stmt = select(Conversation)
    if status:
        stmt = stmt.where(Conversation.status == status)
    if customer_id:
        stmt = stmt.where(Conversation.customer_id == customer_id)
    if unanswered is not None:
        stmt = stmt.where(Conversation.has_unanswered == unanswered)
    if q:
        like = like_pattern(q)
        match_msgs = select(Message.conversation_id).where(Message.content.ilike(like, escape="\\"))
        stmt = stmt.where(or_(Conversation.title.ilike(like, escape="\\"), Conversation.id.in_(match_msgs)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)).all()
    return list(rows), total


def _history_for_agent(conv: Conversation, skip: Message | None = None) -> list[dict[str, str]]:
    out = []
    for m in conv.messages[-HISTORY_FETCH_LIMIT:]:
        if skip is not None and m.id == skip.id:
            continue
        if m.role == MessageRole.CUSTOMER.value:
            out.append({"role": "user", "content": m.content})
        elif m.role in (MessageRole.ASSISTANT.value, MessageRole.AGENT.value):
            out.append({"role": "assistant", "content": m.content})
    return out


def _retrieval_summary(state: dict) -> dict:
    return {
        "standalone_query": state.get("standalone_query"),
        "diagnostics": {
            k: v for k, v in (state.get("retrieval_diagnostics") or {}).items() if k != "config"
        },
        "chunks": [c.to_dict(include_text=False) for c in state.get("retrieved_chunks", [])],
    }


def _unanswered_tail(conv: Conversation, text: str) -> Message | None:
    """The customer's last message, if it has no reply yet and says the same thing.

    That is what a retry looks like after a provider failure: the first attempt saved the message but the
    assistant never answered. Reusing it keeps the transcript free of misleading duplicates.
    """
    if conv.messages and conv.messages[-1].role == MessageRole.CUSTOMER.value and conv.messages[-1].content == text:
        return conv.messages[-1]
    return None


def send_customer_message(db: Session, conversation_id: uuid.UUID, text: str) -> ChatResult:
    # Loaded BEFORE the lock: creating the default settings row commits, and a commit releases row locks.
    assistant_settings = get_assistant_settings(db)
    conv = get_conversation(db, conversation_id, lock=True)
    if conv.status == ConversationStatus.CLOSED.value:
        raise ConflictError("This conversation is closed. Please start a new one.")
    if conv.status == ConversationStatus.RESOLVED.value:
        conv.status = ConversationStatus.OPEN.value  # customer came back: reopen
        conv.failed_attempts = 0
        conv.escalation_offered = False
        conv.closed_at = None

    retry = _unanswered_tail(conv, text)
    history = _history_for_agent(conv, skip=retry)  # excludes the new message
    if retry is not None:
        customer_msg = retry
    else:
        customer_msg = Message(conversation_id=conv.id, role=MessageRole.CUSTOMER.value, content=text, citations=[], meta={})
        db.add(customer_msg)
        conv.messages.append(customer_msg)
    if not conv.title:
        conv.title = " ".join(text.split())[:80]
    conv.updated_at = datetime.now(timezone.utc)
    db.flush()

    if conv.status == ConversationStatus.ESCALATED.value:
        # A human owns this conversation; the bot stays silent.
        db.commit()
        return ChatResult(conv, customer_msg, None, "awaiting_human", True)

    deps = AgentDeps(
        db=db,
        llm=get_chat_llm(),
        embedder=get_embedder(),
        settings=assistant_settings,
        retrieval_config=get_retrieval_config(assistant_settings),
    )
    started = time.perf_counter()
    try:
        state = run_agent(
            deps,
            {
                "user_query": text,
                "conversation_id": str(conv.id),
                "conversation_history": history,
                "failed_attempts": conv.failed_attempts,
                "escalation_offered": conv.escalation_offered,
                "trace": [],
            },
        )
        # A node may swallow a 429 and degrade the answer to "I couldn't find that" - which would be a wrong answer
        # caused by our quota, not by the documents. Treat it as the failure it is.
        if isinstance(deps.llm, ThrottledLLM) and deps.llm.unrecovered is not None:
            raise deps.llm.unrecovered
    except Exception as exc:
        # The customer's message is kept (they did send it) but nothing else changes: no assistant message and
        # no counter movement. A retry of the same text reuses that message instead of adding a duplicate.
        try:
            db.commit()
        except Exception:  # the session itself is unusable (e.g. database error); nothing more to save
            db.rollback()
        if isinstance(exc, RateLimitError):
            raise RateLimitError(
                "The assistant is temporarily unavailable. Please try again later, or ask to speak with a person."
                if exc.daily_limit
                else "The assistant is very busy right now. Please try again in a moment.",
                retry_after=exc.retry_after,
                daily_limit=exc.daily_limit,
            ) from exc
        raise
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    response_type = state["response_type"]
    citations = [c.to_dict() for c in state.get("citations", [])] if response_type == "answer" else []
    meta = {
        "response_type": response_type,
        "intent": state.get("classified_intent"),
        "intent_reason": state.get("intent_reason"),
        "retrieval": _retrieval_summary(state) if state.get("retrieved_chunks") is not None else None,
        "relevance": state.get("relevance_results"),
        "validation": state.get("validation"),
        "confidence_indicators": state.get("confidence_indicators"),
        "escalation_code": state.get("escalation_code") if state.get("escalation_required") else None,
        # Why a question went unanswered / partly answered: feeds the dashboard's content-gaps list.
        "decline_reason": state.get("escalation_reason") if response_type == "no_answer" else None,
        "gap_offered": bool(state.get("gap_offered")),
        "latency_ms": latency_ms,
        "token_usage": state.get("token_usage") if state.get("usage_reported") else None,
        "llm": {"provider": deps.llm.name, "model": deps.llm.model},
        "trace": state.get("trace"),
    }
    assistant_msg = Message(
        conversation_id=conv.id,
        role=MessageRole.ASSISTANT.value,
        content=state["final_response"],
        citations=citations,
        meta=meta,
    )
    db.add(assistant_msg)
    conv.messages.append(assistant_msg)

    conv.failed_attempts = state.get("failed_attempts", conv.failed_attempts)
    # A "yes" is read as accepting a hand-over after a plain no-answer, or after an answer that ended by
    # saying something is not specified and offering human help.
    conv.escalation_offered = response_type == "no_answer" or bool(state.get("gap_offered"))
    if response_type == "no_answer" or (
        state.get("escalation_required") and state.get("escalation_code") == "repeated_failure"
    ):
        conv.has_unanswered = True
    if state.get("escalation_required"):
        db.flush()
        escalation_service.create_escalation(
            db, conv, state.get("escalation_code") or "unknown", state.get("escalation_reason")
        )
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return ChatResult(conv, customer_msg, assistant_msg, response_type, bool(state.get("escalation_required")))


def set_feedback(db: Session, conversation_id: uuid.UUID, message_id: uuid.UUID, value: str | None) -> Message:
    """Rate one assistant answer. The conversation id is the customer's capability token, so only messages
    of THIS conversation can be rated, and only the assistant's own answers."""
    conv = get_conversation(db, conversation_id)
    msg = next((m for m in conv.messages if m.id == message_id), None)
    if msg is None or msg.role != MessageRole.ASSISTANT.value:
        raise NotFoundError("Message not found in this conversation.")
    msg.feedback = value
    msg.feedback_at = datetime.now(timezone.utc) if value else None
    db.commit()
    return msg


def close_conversation(db: Session, conversation_id: uuid.UUID) -> Conversation:
    conv = get_conversation(db, conversation_id)
    conv.status = ConversationStatus.CLOSED.value
    conv.closed_at = datetime.now(timezone.utc)
    db.commit()
    return conv


def resolve_conversation(db: Session, conversation_id: uuid.UUID, note: str | None = None) -> Conversation:
    conv = get_conversation(db, conversation_id)
    now = datetime.now(timezone.utc)
    for esc in conv.escalations:
        if esc.status != "resolved":
            esc.status = "resolved"
            esc.resolved_at = now
            esc.resolution_note = (note or "").strip() or esc.resolution_note
    conv.status = ConversationStatus.RESOLVED.value
    conv.closed_at = now
    db.commit()
    return conv


def add_agent_reply(db: Session, conversation_id: uuid.UUID, text: str) -> Message:
    """A human replies directly in a conversation (also used by the escalation inbox)."""
    conv = get_conversation(db, conversation_id)
    if conv.status == ConversationStatus.CLOSED.value:
        raise ConflictError("This conversation is closed.")
    msg = Message(conversation_id=conv.id, role=MessageRole.AGENT.value, content=text.strip(), citations=[], meta={"human": True})
    db.add(msg)
    for esc in conv.escalations:
        if esc.status == "pending":
            esc.status = "in_review"
            esc.reviewed_at = datetime.now(timezone.utc)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return msg
