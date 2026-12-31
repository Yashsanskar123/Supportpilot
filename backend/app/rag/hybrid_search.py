"""Hybrid retrieval: pgvector semantic search + PostgreSQL full-text search, fused with RRF.

Pipeline (see docs/architecture.md for the narrative):

    normalise -> vector top-N  \
                                 -> Reciprocal Rank Fusion -> relevance gate -> [rerank]
              -> FTS top-M      /     -> near-duplicate removal -> context budget -> evidence

Reciprocal Rank Fusion scores each candidate as ``sum(1 / (k + rank_i))`` over the rankings it
appears in. It needs no score calibration between cosine similarity and ts_rank, which are not
comparable.
"""

from __future__ import annotations

import logging
import re
import uuid

from sqlalchemy import case, func, literal, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document, DocumentStatus
from app.providers.embeddings import EmbeddingProvider
from app.rag.reranking import rerank, tokenize
from app.rag.safety import looks_like_injection
from app.rag.types import RetrievalConfig, RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from had has have how i if in into is it its
    me my of on or our so than that the their them then there these they this to us was we were
    what when where which who why will with would you your please tell about""".split()
)
MAX_QUERY_CHARS = 500
# A keyword-only hit (weak vector similarity) is still admitted when it covers this share of the
# query's significant terms - this keeps exact identifiers / rare terms retrievable.
MIN_KEYWORD_COVERAGE = 0.5
MAX_QUERY_TERMS = 12


def normalize_query(query: str) -> str:
    q = re.sub(r"[\x00-\x1f\x7f]", " ", query)
    q = re.sub(r"\s+", " ", q).strip()
    return q[:MAX_QUERY_CHARS]


def significant_terms(query: str) -> list[str]:
    seen: list[str] = []
    for tok in tokenize(query):
        if tok not in _STOPWORDS and len(tok) > 1 and tok not in seen:
            seen.append(tok)
    return seen


def _to_chunk(row, doc_name: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=row.id,
        document_id=row.document_id,
        document_name=doc_name,
        text=row.text,
        page_number=row.page_number,
        section=row.section,
        token_count=row.token_count,
    )


def rrf_fuse(rankings: list[list[uuid.UUID]], k: int = 60) -> dict[uuid.UUID, float]:
    scores: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedupe(chunks: list[RetrievedChunk], threshold: float = 0.85) -> tuple[list[RetrievedChunk], int]:
    """Drop chunks whose token sets nearly duplicate an already-kept, higher-ranked chunk."""
    kept: list[RetrievedChunk] = []
    kept_sets: list[set[str]] = []
    removed = 0
    for chunk in chunks:
        tokens = set(tokenize(chunk.text))
        if any(_jaccard(tokens, s) >= threshold for s in kept_sets):
            removed += 1
            continue
        kept.append(chunk)
        kept_sets.append(tokens)
    return kept, removed


class HybridRetriever:
    def __init__(self, db: Session, embedder: EmbeddingProvider, document_ids: list[uuid.UUID] | None = None):
        self.db = db
        self.embedder = embedder
        # None = search the whole knowledge base (live chat). A list restricts search to those documents (evaluation).
        self.document_ids = document_ids

    def _scope(self) -> list:
        base = [Document.status == DocumentStatus.INDEXED.value]
        if self.document_ids is not None:
            base.append(Document.id.in_(self.document_ids))
        return base

    # ------------------------------------------------------------------ candidate generation
    def _vector_candidates(self, query_vec: list[float], limit: int) -> list[RetrievedChunk]:
        distance = Chunk.embedding.cosine_distance(query_vec)
        stmt = (
            select(Chunk, Document.filename, (literal(1.0) - distance).label("sim"))
            .join(Document, Document.id == Chunk.document_id)
            .where(*self._scope())
            .order_by(distance)
            .limit(limit)
        )
        out = []
        for rank, (chunk, name, sim) in enumerate(self.db.execute(stmt).all(), start=1):
            rc = _to_chunk(chunk, name)
            rc.vector_similarity, rc.vector_rank = float(sim), rank
            out.append(rc)
        return out

    def _keyword_candidates(
        self, terms: list[str], query_vec: list[float], limit: int
    ) -> list[RetrievedChunk]:
        if limit <= 0 or not terms:
            return []
        # OR semantics: natural-language questions rarely contain every term of the answer chunk.
        # Terms are alphanumeric only (from tokenize), so the tsquery string cannot be malformed.
        terms = terms[:MAX_QUERY_TERMS]
        tsquery = func.to_tsquery("english", " | ".join(terms))
        rank = func.ts_rank_cd(Chunk.tsv, tsquery)
        distance = Chunk.embedding.cosine_distance(query_vec)
        # Per-term stemmed matches, evaluated by PostgreSQL with the same analyzer as the index, so
        # "return" matches "returned". Used for the keyword-coverage relevance gate.
        matched = [
            case((Chunk.tsv.op("@@")(func.to_tsquery("english", t)), 1), else_=0)
            for t in terms
        ]
        stmt = (
            select(
                Chunk,
                Document.filename,
                rank.label("rank"),
                (literal(1.0) - distance).label("sim"),
                (sum(matched[1:], matched[0]) if matched else literal(0)).label("matched"),
            )
            .join(Document, Document.id == Chunk.document_id)
            .where(*self._scope(), Chunk.tsv.op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(limit)
        )
        out = []
        for position, (chunk, name, kw_score, sim, n_matched) in enumerate(
            self.db.execute(stmt).all(), start=1
        ):
            rc = _to_chunk(chunk, name)
            rc.keyword_rank, rc.keyword_score = position, float(kw_score)
            rc.keyword_coverage = int(n_matched) / len(terms)
            rc.vector_similarity = float(sim)
            out.append(rc)
        return out

    # ------------------------------------------------------------------ main entry point
    def retrieve(self, query: str, config: RetrievalConfig | None = None, *, trace: bool = False) -> RetrievalResult:
        settings = get_settings()
        cfg = config or RetrievalConfig()
        normalized = normalize_query(query)
        result = RetrievalResult(query=query, normalized_query=normalized)
        diag = result.diagnostics
        diag["config"] = cfg.model_dump()
        if not normalized:
            diag["reason"] = "empty_query"
            return result

        terms = significant_terms(normalized)
        query_vec = self.embedder.embed_query(normalized)

        vec = self._vector_candidates(query_vec, cfg.vector_candidates)
        kw = self._keyword_candidates(terms, query_vec, cfg.keyword_candidates)
        diag.update(vector_candidates=len(vec), keyword_candidates=len(kw), query_terms=terms)

        # Merge both candidate lists into one record per chunk.
        merged: dict[uuid.UUID, RetrievedChunk] = {}
        for rc in vec:
            merged[rc.chunk_id] = rc
        for rc in kw:
            if rc.chunk_id in merged:
                merged[rc.chunk_id].keyword_rank = rc.keyword_rank
                merged[rc.chunk_id].keyword_score = rc.keyword_score
                merged[rc.chunk_id].keyword_coverage = rc.keyword_coverage
            else:
                merged[rc.chunk_id] = rc

        scores = rrf_fuse(
            [[c.chunk_id for c in vec], [c.chunk_id for c in kw]], k=cfg.rrf_k
        )
        for chunk_id, score in scores.items():
            merged[chunk_id].rrf_score = score
        fused = sorted(merged.values(), key=lambda c: -c.rrf_score)
        diag["fused_candidates"] = len(fused)

        # Relevance gate: never pad the context with weak matches.
        def passes(c: RetrievedChunk) -> bool:
            if c.vector_similarity is not None and c.vector_similarity >= cfg.similarity_threshold:
                return True
            return c.keyword_rank is not None and c.keyword_coverage >= MIN_KEYWORD_COVERAGE

        gated = [c for c in fused if passes(c)]
        diag["below_threshold"] = len(fused) - len(gated)

        if cfg.rerank_enabled and cfg.reranker == "cross_encoder":
            # The gate judges a passage by weak signals: the cosine of the whole passage and how many query words
            # it shares. A clause worded differently from the question ("Room, Board & Nursing" for "room rent") fails
            # both, so it was dropped BEFORE the cross-encoder, the one component that reads question and passage
            # together, ever saw it. So the cross-encoder scores the top fused candidates first; a passage is admitted
            # if the gate passed it (nothing the old pipeline admitted is lost) OR the cross-encoder is confident.
            pool = fused[: cfg.rerank_pool]
            scored = rerank(normalized, pool, "cross_encoder", settings.reranker_model)
            gate_ids = {c.chunk_id for c in gated}
            admit = cfg.rerank_admit_score
            relevant = [
                c for c in scored
                if c.chunk_id in gate_ids or (admit is not None and c.rerank_score is not None and c.rerank_score >= admit)
            ]
            in_pool = {c.chunk_id for c in pool}
            relevant += [c for c in gated if c.chunk_id not in in_pool]  # gate-passers beyond the pool keep their place
            diag["admitted_by_reranker"] = sum(1 for c in relevant if c.chunk_id not in gate_ids)
            diag["reranked_with"] = "cross_encoder"
        else:
            relevant = gated

        if settings.quarantine_suspicious_chunks:
            safe = [c for c in relevant if not looks_like_injection(c.text)]
            diag["quarantined"] = [str(c.chunk_id) for c in relevant if c not in safe]
            if diag["quarantined"]:
                logger.warning("Quarantined %d chunk(s) with injection-like content", len(diag["quarantined"]))
            relevant = safe

        if cfg.rerank_enabled and cfg.reranker != "cross_encoder" and relevant:
            relevant = rerank(normalized, relevant, cfg.reranker, settings.reranker_model)
            diag["reranked_with"] = cfg.reranker

        admitted = list(relevant)
        relevant, removed = dedupe(relevant)
        diag["duplicates_removed"] = removed

        selected: list[RetrievedChunk] = []
        used_tokens = 0
        for c in relevant:
            if len(selected) >= cfg.final_context_size:
                break
            if used_tokens + c.token_count > cfg.max_context_tokens and selected:
                diag["truncated_by_token_budget"] = True
                break
            selected.append(c)
            used_tokens += c.token_count
        for position, c in enumerate(selected, start=1):
            c.final_rank = position
        result.chunks = selected
        if trace:
            admitted_ids, selected_ids, gate_ids_all = {c.chunk_id for c in admitted}, {c.chunk_id for c in selected}, {c.chunk_id for c in gated}
            diag["trace"] = [
                {
                    "chunk_id": str(c.chunk_id), "page": c.page_number, "section": c.section, "tokens": c.token_count,
                    "vector_rank": c.vector_rank, "vector_similarity": c.vector_similarity,
                    "keyword_rank": c.keyword_rank, "keyword_coverage": c.keyword_coverage if c.keyword_rank else None,
                    "rrf": c.rrf_score, "passes_gate": c.chunk_id in gate_ids_all, "rerank_score": c.rerank_score,
                    "admitted": c.chunk_id in admitted_ids, "selected": c.chunk_id in selected_ids, "text": c.text,
                }
                for c in fused
            ]
        diag["context_tokens"] = used_tokens
        diag["selected"] = len(selected)
        if not selected:
            diag["reason"] = "no_relevant_chunks"
        return result
