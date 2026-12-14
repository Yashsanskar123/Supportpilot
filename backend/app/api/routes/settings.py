from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.database import get_db
from app.schemas.settings import AssistantSettingsIn, AssistantSettingsOut
from app.services.settings_service import get_assistant_settings, get_retrieval_config

router = APIRouter(prefix="/api/settings", tags=["settings"], dependencies=[Depends(require_admin)])


def _out(row) -> AssistantSettingsOut:
    return AssistantSettingsOut(
        assistant_name=row.assistant_name,
        business_name=row.business_name,
        business_description=row.business_description,
        system_instructions=row.system_instructions,
        welcome_message=row.welcome_message,
        language=row.language,
        escalation_message=row.escalation_message,
        no_answer_message=row.no_answer_message,
        escalation_keywords=row.escalation_keywords or [],
        max_failed_attempts=row.max_failed_attempts,
        retrieval=get_retrieval_config(row),
        updated_at=row.updated_at,
    )


@router.get("", response_model=AssistantSettingsOut)
def read_settings(db: Session = Depends(get_db)):
    return _out(get_assistant_settings(db))


@router.put("", response_model=AssistantSettingsOut)
def update_settings(body: AssistantSettingsIn, db: Session = Depends(get_db)):
    row = get_assistant_settings(db)
    for field, value in body.model_dump(exclude={"retrieval"}).items():
        setattr(row, field, value)
    row.retrieval = body.retrieval.model_dump()
    db.commit()
    return _out(row)
