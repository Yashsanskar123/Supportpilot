from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.database import get_db
from app.schemas.common import (
    AdminMessage,
    ConversationDetail,
    ConversationSummary,
    HumanReplyRequest,
    Page,
    ResolveRequest,
)
from app.services import conversation_service as cs

router = APIRouter(prefix="/api/conversations", tags=["conversations"], dependencies=[Depends(require_admin)])


@router.get("", response_model=Page[ConversationSummary])
def list_conversations(
    q: str | None = Query(None, max_length=100),
    status: str | None = Query(None, pattern="^(open|escalated|resolved|closed)$"),
    customer_id: str | None = Query(None, max_length=128),
    unanswered: bool | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    items, total = cs.list_conversations(db, q, status, customer_id, unanswered, limit, offset)
    return Page(items=[ConversationSummary.model_validate(c) for c in items], total=total, limit=limit, offset=offset)


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db)):
    return cs.get_conversation(db, conversation_id)


@router.post("/{conversation_id}/reply", response_model=AdminMessage, status_code=201)
def reply(conversation_id: uuid.UUID, body: HumanReplyRequest, db: Session = Depends(get_db)):
    return cs.add_agent_reply(db, conversation_id, body.content)


@router.post("/{conversation_id}/resolve", response_model=ConversationDetail)
def resolve(conversation_id: uuid.UUID, body: ResolveRequest, db: Session = Depends(get_db)):
    cs.resolve_conversation(db, conversation_id, body.note)
    return cs.get_conversation(db, conversation_id)
