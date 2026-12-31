from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import BaseModel, Field


class RetrievalConfig(BaseModel):
    """Tunable retrieval settings (defaults come from env, admins can override per business)."""

    vector_candidates: int = Field(20, ge=1, le=200)
    keyword_candidates: int = Field(20, ge=0, le=200)
    final_context_size: int = Field(5, ge=1, le=20)
    similarity_threshold: float = Field(0.30, ge=0.0, le=1.0)
    rerank_enabled: bool = False
    reranker: str = Field("bm25", pattern="^(bm25|cross_encoder)$")
    max_context_tokens: int = Field(3000, ge=200, le=16000)
    rrf_k: int = Field(60, ge=1, le=1000)
    # Cross-encoder reranking only. The fused top `rerank_pool` candidates are all scored (even ones the cosine /
    # keyword gate would drop), and a candidate whose score is at least `rerank_admit_score` is admitted. None =
    # the reranker only reorders what the gate let through. Calibrate with `python -m app.cli retrieval-explain`.
    rerank_pool: int = Field(30, ge=2, le=100)
    rerank_admit_score: float | None = Field(2.0, ge=-20.0, le=20.0)


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    text: str
    page_number: int | None
    section: str | None
    token_count: int
    vector_similarity: float | None = None  # cosine similarity in [-1, 1]
    vector_rank: int | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    keyword_coverage: float = 0.0  # share of query terms present in the chunk
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_rank: int | None = None

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["chunk_id"] = str(self.chunk_id)
        d["document_id"] = str(self.document_id)
        if not include_text:
            d.pop("text")
        return d


@dataclass
class RetrievalResult:
    query: str
    normalized_query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.chunks


@dataclass
class Citation:
    index: int  # the [n] marker shown to the customer
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    section: str | None
    snippet: str
    highlights: list[str] = field(default_factory=list)  # exact sentences of the chunk that support the answer

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
