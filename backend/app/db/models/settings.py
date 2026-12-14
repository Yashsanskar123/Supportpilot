from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base, utcnow


class AssistantSettings(Base):
    """Single-row table (id = 1) holding the business-specific assistant configuration."""

    __tablename__ = "assistant_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    assistant_name: Mapped[str] = mapped_column(String(80))
    business_name: Mapped[str] = mapped_column(String(120))
    business_description: Mapped[str] = mapped_column(Text, default="")
    system_instructions: Mapped[str] = mapped_column(Text, default="")
    welcome_message: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(40), default="English")
    escalation_message: Mapped[str] = mapped_column(Text)
    no_answer_message: Mapped[str] = mapped_column(Text)
    escalation_keywords: Mapped[list[Any]] = mapped_column(JSONB, default=list)
    max_failed_attempts: Mapped[int] = mapped_column(Integer, default=2)
    retrieval: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
