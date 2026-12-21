"""Searching a message topic by topic.

A customer message often covers more than one topic ("How long is shipping and what is the return window?",
"The warranty doesn't cover my screen. Does that mean I can't return the phone?"). Searched as ONE query, the
best-matching section wins and the other topic's section can miss the relevance gate, so the model never sees it
and (correctly, given what it saw) says the documents do not cover it. These helpers split such a message into its
parts without calling a model, and merge the per-part results so every part gets its best passage."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from app.rag.types import RetrievalConfig, RetrievedChunk

if TYPE_CHECKING:
    from app.rag.hybrid_search import HybridRetriever

MAX_PARTS = 4

_QUESTION_WORDS = r"(?:what|how|when|where|which|who|why|can|could|do|does|is|are|will|would|should)"
_CLAUSE_SPLIT = re.compile(rf"\s*(?:\?\s+|,?\s*\b(?:and|also|plus)\b\s+)(?={_QUESTION_WORDS}\b)", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _substantial(parts: list[str]) -> list[str]:
    cleaned = [p.strip(" ?!,.") for p in parts]
    return [p for p in cleaned if len(p.split()) >= 3]


def split_compound_question(text: str) -> list[str]:
    """Splits only where a second question clause starts (and/also/plus/"?" followed by a question word), so
    "return it and get a refund" stays whole. Returns [] unless there are at least two substantial parts."""
    parts = _substantial(_CLAUSE_SPLIT.split(text or ""))
    return [f"{p}?" for p in parts[:MAX_PARTS]] if len(parts) >= 2 else []


def deterministic_queries(text: str) -> list[str]:
    """The parts of a message worth searching separately: each sentence, and each question clause inside it.
    [] when the message is a single part (the ordinary case: one search is right)."""
    out: list[str] = []
    for sentence in _substantial(_SENTENCE_SPLIT.split((text or "").strip())):
        out += split_compound_question(sentence) or [sentence]
    unique = list(dict.fromkeys(q for q in out if q))
    return unique[:MAX_PARTS] if len(unique) >= 2 else []


def search_many(retriever: "HybridRetriever", queries: list[str], cfg: RetrievalConfig):
    """Runs every query and interleaves the results, so each part gets its best chunk before any part gets a second.
    Returns (merged chunks within the context limits, [(query, RetrievalResult)])."""
    per_query = [(q, retriever.retrieve(q, cfg)) for q in queries]
    merged: list[RetrievedChunk] = []
    seen: set = set()
    tokens = 0
    depth = max((len(r.chunks) for _, r in per_query), default=0)
    for rank in range(depth):
        for _, res in per_query:
            if rank >= len(res.chunks):
                continue
            chunk = res.chunks[rank]
            if chunk.chunk_id in seen or len(merged) >= cfg.final_context_size:
                continue
            if merged and tokens + chunk.token_count > cfg.max_context_tokens:
                continue
            seen.add(chunk.chunk_id)
            tokens += chunk.token_count
            merged.append(chunk)
    for i, chunk in enumerate(merged, start=1):
        chunk.final_rank = i
    return merged, per_query
