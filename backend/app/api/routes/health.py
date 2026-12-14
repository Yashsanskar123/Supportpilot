from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import get_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    """Liveness + database check. Does not call the LLM (that would cost money / leak latency)."""
    db_ok, vector_ok = True, False
    try:
        db.execute(text("SELECT 1"))
        vector_ok = bool(db.scalar(text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")))
    except Exception:
        db_ok = False
    s = get_settings()
    return {
        "status": "ok" if db_ok and vector_ok else "degraded",
        "database": db_ok,
        "pgvector": vector_ok,
        "llm_provider": s.llm_provider,
        "embedding_provider": s.embedding_provider,
    }
