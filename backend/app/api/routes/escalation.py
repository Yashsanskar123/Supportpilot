from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.database import get_db
from app.schemas.common import AdminMessage, EscalationDetail, EscalationOut, HumanReplyRequest, ResolveRequest
from app.services import escalation_service as es

router = APIRouter(prefix="/api/escalations", tags=["escalations"], dependencies=[Depends(require_admin)])


def _detail(esc) -> EscalationDetail:
    d = EscalationDetail.model_validate(esc)
    d.conversation_title = esc.conversation.title
    d.customer_id = esc.conversation.customer_id
    return d


@router.get("", response_model=list[EscalationOut])
def list_escalations(status: str | None = Query(None, pattern="^(pending|in_review|resolved)$"), db: Session = Depends(get_db)):
    return es.list_escalations(db, status)


@router.get("/{escalation_id}", response_model=EscalationDetail)
def get_escalation(escalation_id: uuid.UUID, db: Session = Depends(get_db)):
    return _detail(es.get_escalation(db, escalation_id))


@router.post("/{escalation_id}/review", response_model=EscalationDetail)
def start_review(escalation_id: uuid.UUID, db: Session = Depends(get_db)):
    return _detail(es.start_review(db, escalation_id))


@router.post("/{escalation_id}/reply", response_model=AdminMessage, status_code=201)
def reply(escalation_id: uuid.UUID, body: HumanReplyRequest, db: Session = Depends(get_db)):
    return es.human_reply(db, escalation_id, body.content)


@router.post("/{escalation_id}/resolve", response_model=EscalationDetail)
def resolve(escalation_id: uuid.UUID, body: ResolveRequest, db: Session = Depends(get_db)):
    return _detail(es.resolve_escalation(db, escalation_id, body.note))
