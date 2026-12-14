"""Human escalation workflow (in-app only: no email/ticket integration is implied)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Conversation, ConversationStatus, Escalation, EscalationStatus, Message, MessageRole

SNAPSHOT_MESSAGES = 20


def _snapshot(conv: Conversation) -> list[dict]:
    msgs = [m for m in conv.messages if m.role != MessageRole.SYSTEM.value][-SNAPSHOT_MESSAGES:]
    return [
        {"role": m.role, "content": m.content, "at": m.created_at.isoformat(), "citations": m.citations or []}
        for m in msgs
    ]


def create_escalation(db: Session, conv: Conversation, code: str, detail: str | None) -> Escalation:
    """Marks the conversation as needing a human and records why. Idempotent while one is open."""
    existing = next(
        (e for e in conv.escalations if e.status != EscalationStatus.RESOLVED.value), None
    )
    conv.status = ConversationStatus.ESCALATED.value
    if existing is not None:
        return existing
    esc = Escalation(
        conversation_id=conv.id,
        reason_code=code,
        reason_detail=detail,
        status=EscalationStatus.PENDING.value,
        history_snapshot=_snapshot(conv),
    )
    db.add(esc)
    db.flush()
    conv.escalations.append(esc)
    return esc


def get_escalation(db: Session, escalation_id: uuid.UUID) -> Escalation:
    esc = db.get(Escalation, escalation_id)
    if esc is None:
        raise NotFoundError("Escalation not found.")
    return esc


def list_escalations(db: Session, status: str | None = None) -> list[Escalation]:
    stmt = select(Escalation).order_by(Escalation.created_at.desc())
    if status:
        stmt = stmt.where(Escalation.status == status)
    return list(db.scalars(stmt))


def start_review(db: Session, escalation_id: uuid.UUID) -> Escalation:
    esc = get_escalation(db, escalation_id)
    if esc.status == EscalationStatus.PENDING.value:
        esc.status = EscalationStatus.IN_REVIEW.value
        esc.reviewed_at = datetime.now(timezone.utc)
        db.commit()
    return esc


def human_reply(db: Session, escalation_id: uuid.UUID, text: str) -> Message:
    esc = get_escalation(db, escalation_id)
    if esc.status == EscalationStatus.RESOLVED.value:
        raise ConflictError("This escalation is already resolved.")
    conv = esc.conversation
    if esc.status == EscalationStatus.PENDING.value:
        esc.status = EscalationStatus.IN_REVIEW.value
        esc.reviewed_at = datetime.now(timezone.utc)
    msg = Message(conversation_id=conv.id, role=MessageRole.AGENT.value, content=text.strip(), citations=[], meta={"human": True})
    db.add(msg)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return msg


def resolve_escalation(db: Session, escalation_id: uuid.UUID, note: str | None) -> Escalation:
    esc = get_escalation(db, escalation_id)
    now = datetime.now(timezone.utc)
    esc.status = EscalationStatus.RESOLVED.value
    esc.resolved_at = now
    esc.resolution_note = (note or "").strip() or None
    conv = esc.conversation
    conv.status = ConversationStatus.RESOLVED.value
    conv.closed_at = now
    db.commit()
    return esc


def count_open(db: Session) -> int:
    return db.scalar(
        select(func.count()).select_from(Escalation).where(Escalation.status != EscalationStatus.RESOLVED.value)
    ) or 0
