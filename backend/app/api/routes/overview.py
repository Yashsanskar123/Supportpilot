"""Dashboard overview: every number comes from the database."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.database import get_db
from app.db.models import Conversation, Document, Escalation, Message
from app.services import insights_service

ESCALATION_LABELS = {
    "human_request": "customer asked for a person",
    "sensitive": "sensitive topic",
    "business_rule": "business rule matched",
    "repeated_failure": "repeated failed answers",
}

router = APIRouter(prefix="/api/overview", tags=["overview"], dependencies=[Depends(require_admin)])


@router.get("")
def overview(db: Session = Depends(get_db)) -> dict:
    conv_counts = dict(db.execute(select(Conversation.status, func.count()).group_by(Conversation.status)).all())
    doc_counts = dict(db.execute(select(Document.status, func.count()).group_by(Document.status)).all())
    esc_counts = dict(db.execute(select(Escalation.status, func.count()).group_by(Escalation.status)).all())
    unanswered = db.scalar(select(func.count()).select_from(Conversation).where(Conversation.has_unanswered.is_(True))) or 0

    events: list[tuple[datetime, dict]] = []
    for c in db.scalars(select(Conversation).order_by(Conversation.created_at.desc()).limit(8)):
        events.append((c.created_at, {"type": "conversation", "text": f"New conversation: {c.title or 'Untitled'}", "id": str(c.id), "at": c.created_at.isoformat()}))
    for e in db.scalars(select(Escalation).order_by(Escalation.created_at.desc()).limit(8)):
        events.append((e.created_at, {"type": "escalation", "text": f"Escalated: {ESCALATION_LABELS.get(e.reason_code, e.reason_code)}", "id": str(e.conversation_id), "at": e.created_at.isoformat()}))
    for d in db.scalars(select(Document).order_by(Document.uploaded_at.desc()).limit(8)):
        events.append((d.uploaded_at, {"type": "document", "text": f"Document {d.filename} — {d.status}", "id": str(d.id), "at": d.uploaded_at.isoformat()}))
    recent = [e for _, e in sorted(events, key=lambda x: x[0], reverse=True)[:10]]

    return {
        "conversations": {
            "total": sum(conv_counts.values()),
            "open": conv_counts.get("open", 0),
            "escalated": conv_counts.get("escalated", 0),
            "resolved": conv_counts.get("resolved", 0),
            "closed": conv_counts.get("closed", 0),
            "with_unanswered_questions": unanswered,
        },
        "documents": {"total": sum(doc_counts.values()), "indexed": doc_counts.get("indexed", 0), "failed": doc_counts.get("failed", 0), "processing": doc_counts.get("processing", 0) + doc_counts.get("uploaded", 0)},
        "escalations": {"pending": esc_counts.get("pending", 0), "in_review": esc_counts.get("in_review", 0), "resolved": esc_counts.get("resolved", 0)},
        "messages_total": db.scalar(select(func.count()).select_from(Message)) or 0,
        "recent_activity": recent,
    }


@router.get("/insights")
def insights(days: int = 30, db: Session = Depends(get_db)) -> dict:
    """What to act on: questions the documents could not answer, and answers customers rated down."""
    days = min(max(days, 1), 365)
    return {
        "days": days,
        "content_gaps": insights_service.content_gaps(db, days),
        "downvoted_answers": insights_service.downvoted_answers(db, days),
        "feedback": insights_service.feedback_counts(db, days),
    }
