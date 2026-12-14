from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.rag.types import RetrievalConfig


class AssistantSettingsIn(BaseModel):
    assistant_name: str = Field(min_length=1, max_length=80)
    business_name: str = Field(min_length=1, max_length=120)
    business_description: str = Field(default="", max_length=2000)
    system_instructions: str = Field(default="", max_length=4000)
    welcome_message: str = Field(min_length=1, max_length=1000)
    language: str = Field(min_length=2, max_length=40)
    escalation_message: str = Field(min_length=1, max_length=1000)
    no_answer_message: str = Field(min_length=1, max_length=1000)
    escalation_keywords: list[str] = Field(default_factory=list, max_length=50)
    max_failed_attempts: int = Field(default=2, ge=1, le=10)
    retrieval: RetrievalConfig

    @field_validator("escalation_keywords")
    @classmethod
    def _clean_keywords(cls, v: list[str]) -> list[str]:
        cleaned = []
        for kw in v:
            kw = kw.strip()
            if kw and len(kw) <= 60 and kw.lower() not in (c.lower() for c in cleaned):
                cleaned.append(kw)
        return cleaned


class AssistantSettingsOut(AssistantSettingsIn):
    updated_at: datetime
