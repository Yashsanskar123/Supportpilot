from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


# ---- auth
class LoginRequest(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=1, max_length=72)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    email: str
    must_change_password: bool = False


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    new_password: str = Field(min_length=1, max_length=200)


class CreateUserRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=200)  # a temporary password; the person must change it at first sign-in


class ResetPasswordRequest(BaseModel):
    password: str = Field(min_length=1, max_length=200)


class TeamMember(ORM):
    id: uuid.UUID
    email: str
    role: str
    is_active: bool
    must_change_password: bool
    created_at: datetime
    last_login_at: datetime | None = None
    is_you: bool = False


class UserOut(ORM):
    id: uuid.UUID
    email: str
    role: str
    must_change_password: bool = False


# ---- documents
class DocumentOut(ORM):
    id: uuid.UUID
    filename: str
    file_type: str
    size_bytes: int
    status: str
    error_message: str | None
    page_count: int | None
    chunk_count: int
    embedding_model: str | None
    uploaded_at: datetime
    indexed_at: datetime | None


class DocumentDetail(DocumentOut):
    ingestion_log: list[dict[str, Any]]


class ChunkPreview(ORM):
    id: uuid.UUID
    chunk_index: int
    text: str
    page_number: int | None
    section: str | None
    token_count: int


# ---- conversations
class CitationOut(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None = None
    section: str | None = None
    snippet: str
    highlights: list[str] = []


class PublicMessage(ORM):
    id: uuid.UUID
    role: str
    content: str
    citations: list[CitationOut] = []
    feedback: str | None = None
    created_at: datetime


class FeedbackRequest(BaseModel):
    value: Literal["up", "down"] | None = None  # null clears the rating


class AdminMessage(PublicMessage):
    meta: dict[str, Any] = {}


class EscalationOut(ORM):
    id: uuid.UUID
    conversation_id: uuid.UUID
    reason_code: str
    reason_detail: str | None
    status: str
    resolution_note: str | None
    created_at: datetime
    reviewed_at: datetime | None
    resolved_at: datetime | None


class EscalationDetail(EscalationOut):
    history_snapshot: list[dict[str, Any]]
    conversation_title: str | None = None
    customer_id: str | None = None


class ConversationSummary(ORM):
    id: uuid.UUID
    customer_id: str | None
    title: str | None
    status: str
    has_unanswered: bool
    failed_attempts: int
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[AdminMessage]
    escalations: list[EscalationOut]


class PublicConversation(ORM):
    id: uuid.UUID
    status: str
    messages: list[PublicMessage]


# ---- chat
class CreateConversationRequest(BaseModel):
    customer_id: str | None = Field(default=None, max_length=128)


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    status: str
    response_type: str
    escalated: bool
    customer_message: PublicMessage
    assistant_message: PublicMessage | None


class PublicConfig(BaseModel):
    assistant_name: str
    business_name: str
    welcome_message: str
    language: str


class HumanReplyRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class ResolveRequest(BaseModel):
    note: str | None = Field(default=None, max_length=2000)
