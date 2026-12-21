"""What the dashboard owner should act on: questions the assistant could not answer, and answers customers disliked.

Everything is derived from stored messages; nothing here calls an LLM."""

from __future__ import annotations

import re
import uuid
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Message
from app.db.models.conversation import MessageRole

_REASON_LABELS = {
    "no_relevant_chunks": "nothing relevant found in the documents",
    "model_declined": "the documents did not contain the answer",
    "validation_failed": "the drafted answer could not be verified",
}
_NON_WORD = re.compile(r"[^\w\s₹$€£]", re.UNICODE)


def normalize_question(text: str) -> str:
    """Lowercase, drop punctuation, collapse spaces: 'Do you ship abroad?' and 'do you ship abroad' group together.
    Deliberately exact: it never merges questions that merely look alike."""
    return " ".join(_NON_WORD.sub(" ", (text or "").lower()).split())


def _reason(meta: dict[str, Any]) -> str:
    raw = (meta.get("decline_reason") or "").removeprefix("no_answer:")
    if raw in _REASON_LABELS:
        return _REASON_LABELS[raw]
    if (meta.get("relevance") or {}).get("sufficient") is False:  # messages stored before decline_reason existed
        return _REASON_LABELS["no_relevant_chunks"]
    return "the documents did not contain the answer"


def _since(days: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=max(days, 1))


def _preceding_questions(db: Session, answers: list[Message]) -> dict[uuid.UUID, str]:
    """For each assistant message, the customer message that came right before it in the same conversation."""
    if not answers:
        return {}
    conv_ids = {a.conversation_id for a in answers}
    by_conv: dict[uuid.UUID, list[tuple[datetime, str]]] = defaultdict(list)
    rows = db.execute(
        select(Message.conversation_id, Message.created_at, Message.content)
        .where(Message.conversation_id.in_(conv_ids), Message.role == MessageRole.CUSTOMER.value)
        .order_by(Message.created_at)
    ).all()
    for conv_id, at, content in rows:
        by_conv[conv_id].append((at, content))
    out: dict[uuid.UUID, str] = {}
    for a in answers:
        history = by_conv.get(a.conversation_id, [])
        i = bisect_left([h[0] for h in history], a.created_at)
        if i > 0:
            out[a.id] = history[i - 1][1]
    return out


def content_gaps(db: Session, days: int = 30, limit: int = 10) -> list[dict[str, Any]]:
    """Questions customers asked that the documents could not (fully) answer, most frequent first."""
    answers = list(
        db.scalars(
            select(Message)
            .where(
                Message.role == MessageRole.ASSISTANT.value,
                Message.created_at >= _since(days),
                (Message.meta["response_type"].astext == "no_answer") | (Message.meta["gap_offered"].astext == "true"),
            )
            .order_by(Message.created_at.desc())
            .limit(2000)
        )
    )
    questions = _preceding_questions(db, answers)
    groups: dict[str, dict[str, Any]] = {}
    for a in answers:  # newest first, so the first sighting is the latest
        text = questions.get(a.id)
        key = normalize_question(text or "")
        if not key:
            continue
        kind = "no_answer" if (a.meta or {}).get("response_type") == "no_answer" else "partial"
        g = groups.setdefault(
            key,
            {"question": text.strip(), "count": 0, "last_seen": a.created_at.isoformat(), "conversation_id": str(a.conversation_id),
             "kind": kind, "reason": _reason(a.meta or {}), "_conversations": set()},
        )
        g["count"] += 1
        g["_conversations"].add(a.conversation_id)
        if kind == "no_answer":
            g["kind"] = "no_answer"  # any full miss makes it a full miss
    ranked = sorted(groups.values(), key=lambda g: (g["count"], g["last_seen"]), reverse=True)  # most asked, then newest
    for g in ranked:
        g["conversations"] = len(g.pop("_conversations"))
    return ranked[:limit]


def downvoted_answers(db: Session, days: int = 30, limit: int = 10) -> list[dict[str, Any]]:
    answers = list(
        db.scalars(
            select(Message)
            .where(Message.role == MessageRole.ASSISTANT.value, Message.feedback == "down", Message.created_at >= _since(days))
            .order_by(Message.feedback_at.desc().nullslast())
            .limit(limit)
        )
    )
    questions = _preceding_questions(db, answers)
    return [
        {
            "message_id": str(a.id),
            "conversation_id": str(a.conversation_id),
            "question": questions.get(a.id),
            "answer": a.content[:400],
            "at": (a.feedback_at or a.created_at).isoformat(),
        }
        for a in answers
    ]


def feedback_counts(db: Session, days: int = 30) -> dict[str, int]:
    rows = db.execute(
        select(Message.feedback, func.count())
        .where(Message.feedback.is_not(None), Message.created_at >= _since(days))
        .group_by(Message.feedback)
    ).all()
    counts = dict(rows)
    return {"up": counts.get("up", 0), "down": counts.get("down", 0)}
