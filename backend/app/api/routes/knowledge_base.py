"""Knowledge-base tooling for admins: test retrieval without calling the LLM."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.database import get_db
from app.providers.embeddings import get_embedder
from app.rag.hybrid_search import HybridRetriever
from app.rag.types import RetrievalConfig
from app.services.settings_service import get_assistant_settings, get_retrieval_config

router = APIRouter(prefix="/api/knowledge-base", tags=["knowledge-base"], dependencies=[Depends(require_admin)])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    config: RetrievalConfig | None = None  # override for experiments; defaults to saved settings


@router.post("/search")
def search(body: SearchRequest, db: Session = Depends(get_db)) -> dict:
    cfg = body.config or get_retrieval_config(get_assistant_settings(db))
    result = HybridRetriever(db, get_embedder()).retrieve(body.query, cfg)
    return {
        "query": result.query,
        "normalized_query": result.normalized_query,
        "results": [c.to_dict() for c in result.chunks],
        "diagnostics": result.diagnostics,
    }
