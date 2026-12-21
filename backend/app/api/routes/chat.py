"""Customer-facing chat API.

Access model: a conversation id is an unguessable UUID that acts as a capability token for that
conversation. There is no customer login in this version (documented limitation).
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import limit_chat
from app.core.exceptions import NotFoundError
from app.db.database import get_db
from app.db.models import Chunk, Document
from app.schemas.common import (
    ChatResponse,
    CreateConversationRequest,
    FeedbackRequest,
    PublicConfig,
    PublicConversation,
    PublicMessage,
    SendMessageRequest,
)
from app.services import conversation_service as cs
from app.services.settings_service import get_assistant_settings

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.get("/config", response_model=PublicConfig)
def public_config(db: Session = Depends(get_db)):
    return get_assistant_settings(db)


@router.post("/conversations", response_model=PublicConversation, status_code=201, dependencies=[Depends(limit_chat)])
def create_conversation(body: CreateConversationRequest, db: Session = Depends(get_db)):
    conv = cs.create_conversation(db, body.customer_id)
    return PublicConversation(id=conv.id, status=conv.status, messages=[])


@router.get("/conversations/{conversation_id}", response_model=PublicConversation)
def get_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db)):
    conv = cs.get_conversation(db, conversation_id)
    return PublicConversation(
        id=conv.id, status=conv.status, messages=[PublicMessage.model_validate(m) for m in conv.messages if m.role != "system"]
    )


@router.post("/conversations/{conversation_id}/messages", response_model=ChatResponse, dependencies=[Depends(limit_chat)])
def send_message(conversation_id: uuid.UUID, body: SendMessageRequest, db: Session = Depends(get_db)):
    content = body.content.strip()
    if not content:
        from app.core.exceptions import ValidationFailed

        raise ValidationFailed("Message cannot be empty.")
    result = cs.send_customer_message(db, conversation_id, content)
    return ChatResponse(
        conversation_id=result.conversation.id,
        status=result.conversation.status,
        response_type=result.response_type,
        escalated=result.escalated,
        customer_message=PublicMessage.model_validate(result.customer_message),
        assistant_message=PublicMessage.model_validate(result.assistant_message) if result.assistant_message else None,
    )


@router.put(
    "/conversations/{conversation_id}/messages/{message_id}/feedback",
    response_model=PublicMessage,
    dependencies=[Depends(limit_chat)],
)
def rate_message(conversation_id: uuid.UUID, message_id: uuid.UUID, body: FeedbackRequest, db: Session = Depends(get_db)):
    return PublicMessage.model_validate(cs.set_feedback(db, conversation_id, message_id, body.value))


@router.post("/conversations/{conversation_id}/close", response_model=PublicConversation)
def close_conversation(conversation_id: uuid.UUID, db: Session = Depends(get_db)):
    conv = cs.close_conversation(db, conversation_id)
    return PublicConversation(
        id=conv.id, status=conv.status, messages=[PublicMessage.model_validate(m) for m in conv.messages if m.role != "system"]
    )


@router.get("/conversations/{conversation_id}/citations/{chunk_id}")
def citation_preview(conversation_id: uuid.UUID, chunk_id: uuid.UUID, db: Session = Depends(get_db)):
    """Source preview. Only chunks actually cited in THIS conversation can be viewed."""
    conv = cs.get_conversation(db, conversation_id)
    cited = {c["chunk_id"] for m in conv.messages for c in (m.citations or [])}
    if str(chunk_id) not in cited:
        raise NotFoundError("Source not found in this conversation.")
    row = db.execute(
        select(Chunk, Document.filename).join(Document, Document.id == Chunk.document_id).where(Chunk.id == chunk_id)
    ).first()
    if row is None:
        raise NotFoundError("This source is no longer available (the document may have been removed).")
    chunk, filename = row
    return {
        "chunk_id": str(chunk.id),
        "document_name": filename,
        "page_number": chunk.page_number,
        "section": chunk.section,
        "text": chunk.text,
    }
