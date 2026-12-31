"""Why does search miss a passage? Evidence, not guesses.

``analyze_chunks`` answers two questions about an indexed document, for any document and any embedding model:

* How much of each chunk can the embedding model actually read? Embedding models truncate their input (all-MiniLM-L6-v2
  stops after 256 word pieces). Text past that point is invisible to semantic search; only keyword search can find it.
* For a phrase you care about ("20,000", "Lasik"), which chunk holds it, and is it inside or beyond that window?

``retrieval_budget_warnings`` flags settings that cap the number of passages below what was asked for (a context-token
budget smaller than the passages it is meant to hold silently turns "5 passages" into 1 or 2)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from app.providers.embeddings.base import EmbeddingProvider
from app.rag.types import RetrievalConfig


class ChunkLike(Protocol):
    chunk_index: int
    text: str
    page_number: int | None
    section: str | None
    token_count: int


@dataclass
class FindHit:
    chunk_index: int
    page: int | None
    section: str | None
    offset_tokens: int | None  # where the phrase starts, in the embedding model's tokens
    inside_window: bool | None  # None when the model's window is unknown


@dataclass
class ChunkRow:
    index: int
    page: int | None
    section: str | None
    chunker_tokens: int
    model_tokens: int | None
    unseen_tokens: int | None  # the part beyond the embedding window
    preview: str


@dataclass
class Report:
    window: int | None
    rows: list[ChunkRow]
    finds: dict[str, list[FindHit]] = field(default_factory=dict)

    @property
    def chunks_over_window(self) -> int:
        return sum(1 for r in self.rows if r.unseen_tokens)

    @property
    def unseen_share(self) -> float | None:
        """Share of all text (in model tokens) that lies beyond the embedding window."""
        total = sum(r.model_tokens or 0 for r in self.rows)
        if not self.window or not total:
            return None
        return sum(r.unseen_tokens or 0 for r in self.rows) / total


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Case-insensitive, and tolerant of how PDFs spread numbers and words ("20,000", "20, 000", "Room  rent")."""
    parts = [re.escape(p) for p in re.split(r"[\s,]+", phrase.strip()) if p]
    return re.compile(r"[\s,]+".join(parts), re.IGNORECASE)


def analyze_chunks(chunks: Sequence[ChunkLike], embedder: EmbeddingProvider, finds: Sequence[str] = ()) -> Report:
    window = embedder.max_window
    rows: list[ChunkRow] = []
    for c in chunks:
        model_tokens = embedder.window_tokens(c.text)
        unseen = max(0, model_tokens - window) if (model_tokens is not None and window) else None
        rows.append(ChunkRow(c.chunk_index, c.page_number, c.section, c.token_count, model_tokens, unseen,
                             " ".join(c.text.split())[:90]))
    report = Report(window=window, rows=rows)
    for phrase in finds:
        pattern = _phrase_pattern(phrase)
        hits: list[FindHit] = []
        for c in chunks:
            m = pattern.search(c.text)
            if not m:
                continue
            offset = embedder.window_tokens(c.text[: m.start()]) if window else None
            hits.append(FindHit(c.chunk_index, c.page_number, c.section, offset,
                                None if offset is None or not window else offset < window))
        report.finds[phrase] = hits
    return report


def retrieval_budget_warnings(cfg: RetrievalConfig, chunk_size_tokens: int) -> list[str]:
    """Settings that cannot deliver what they say. A passage is admitted only if it fits the remaining token budget
    (the first one always is), so a small budget quietly caps the number of passages."""
    fits = max(1, cfg.max_context_tokens // max(chunk_size_tokens, 1))
    if fits >= cfg.final_context_size:
        return []
    return [
        f"Context budget {cfg.max_context_tokens} tokens holds about {fits} passage(s) of up to {chunk_size_tokens} tokens, "
        f"but {cfg.final_context_size} were requested. Raise the budget to about {cfg.final_context_size * chunk_size_tokens}, "
        f"or use smaller chunks."
    ]


def format_report(report: Report, *, name: str) -> str:
    lines = [f"Chunk report for {name}", ""]
    w = report.window
    lines.append(f"Embedding model reads at most: {w} tokens per passage" if w else
                 "Embedding model window: unknown (not reported by this provider)")
    lines += ["", f"{'#':>3} {'page':>4} {'chunker':>7} {'model':>6} {'unseen':>6}  section / start", "-" * 78]
    for r in report.rows:
        lines.append(f"{r.index:>3} {str(r.page or '-'):>4} {r.chunker_tokens:>7} {str(r.model_tokens or '-'):>6} "
                     f"{str(r.unseen_tokens if r.unseen_tokens is not None else '-'):>6}  "
                     f"{(r.section or '(no heading)')[:28]} | {r.preview}")
    lines.append("")
    if w:
        share = report.unseen_share
        lines.append(f"{report.chunks_over_window} of {len(report.rows)} chunks are longer than the window"
                     + (f"; {share:.0%} of all text is beyond it (visible to keyword search only)." if share is not None else "."))
    for phrase, hits in report.finds.items():
        lines += ["", f'Phrase "{phrase}":']
        if not hits:
            lines.append("  not found in any chunk (parsing may have dropped or garbled it)")
        for h in hits:
            where = "" if h.inside_window is None else (
                f"  -> token {h.offset_tokens}: INSIDE the window" if h.inside_window
                else f"  -> token {h.offset_tokens}: BEYOND the window (semantic search cannot see it)")
            lines.append(f"  chunk {h.chunk_index}, page {h.page or '-'}, {h.section or '(no heading)'}{where}")
    return "\n".join(lines)


def explain_row(row: dict[str, Any], cfg: RetrievalConfig) -> str:
    """One plain-words reason why a candidate did or did not reach the model."""
    if row["selected"]:
        return "selected"
    if row["admitted"]:
        return "admitted but cut by the passage or token limit (or a near-duplicate)"
    if row["vector_rank"] is None and row["keyword_rank"] is None:
        return "was in neither candidate list"
    if cfg.rerank_enabled and cfg.reranker == "cross_encoder":
        if row["rerank_score"] is None:
            return f"fused rank is beyond the rerank pool ({cfg.rerank_pool}) and it failed the gate"
        if cfg.rerank_admit_score is not None and row["rerank_score"] < cfg.rerank_admit_score:
            return f"failed the gate and its reranker score {row['rerank_score']:.1f} is below the admit score {cfg.rerank_admit_score}"
        return "failed the gate and the admit score is switched off"
    return "failed the relevance gate (similarity below the threshold and too few query words matched)"


def format_trace(rows: Sequence[dict[str, Any]], cfg: RetrievalConfig, expect: Sequence[str] = (), limit: int = 20) -> str:
    patterns = [(e, _phrase_pattern(e)) for e in expect]
    order = sorted(rows, key=lambda r: (not r["selected"], not r["admitted"], -(r["rrf"] or 0)))
    num = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
    lines = [f"{'':1} {'sel':>3} {'adm':>3} {'gate':>4} {'vec#':>4} {'sim':>5} {'kw#':>4} {'cov':>4} {'rrf':>6} {'rerank':>6} {'pg':>3}  start of passage",
             "-" * 100]
    for r in order[:limit]:
        star = "★" if any(p.search(r["text"]) for _, p in patterns) else " "
        lines.append(f"{star} {'yes' if r['selected'] else '':>3} {'yes' if r['admitted'] else '':>3} {'yes' if r['passes_gate'] else 'no':>4} "
                     f"{num(r['vector_rank'], 'd'):>4} {num(r['vector_similarity'], '.2f'):>5} {num(r['keyword_rank'], 'd'):>4} "
                     f"{num(r['keyword_coverage'], '.2f'):>4} {r['rrf']:.4f} {num(r['rerank_score'], '.1f'):>6} {str(r['page'] or '-'):>3}  "
                     f"{' '.join(r['text'].split())[:55]}")
    for phrase, pattern in patterns:
        hits = [r for r in rows if pattern.search(r["text"])]
        lines.append("")
        if not hits:
            lines.append(f'★ "{phrase}": no candidate contains it (the passage is not retrievable at all: check chunking/parsing).')
        for r in hits:
            lines.append(f'★ "{phrase}": page {r["page"] or "-"}, vector rank {r["vector_rank"] or "-"}, keyword rank {r["keyword_rank"] or "-"} -> {explain_row(r, cfg)}')
    return "\n".join(lines)
