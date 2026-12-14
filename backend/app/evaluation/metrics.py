"""Pure metric functions (no I/O) so they can be unit-tested exactly."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def recall_at_k(retrieved_docs: Sequence[str], expected_docs: Sequence[str], k: int) -> float | None:
    """Share of expected documents that appear among the top-k retrieved chunks' documents."""
    if not expected_docs:
        return None
    top = {d.lower() for d in retrieved_docs[:k]}
    return sum(1 for d in expected_docs if d.lower() in top) / len(set(d.lower() for d in expected_docs))


def precision_at_k(retrieved_docs: Sequence[str], expected_docs: Sequence[str], k: int) -> float | None:
    """Share of the top-k retrieved chunks that come from an expected document.
    Denominator is the number of chunks actually retrieved (<= k); 0.0 if nothing was retrieved."""
    if not expected_docs:
        return None
    top = retrieved_docs[:k]
    if not top:
        return 0.0
    expected = {d.lower() for d in expected_docs}
    return sum(1 for d in top if d.lower() in expected) / len(top)


def reciprocal_rank(retrieved_docs: Sequence[str], expected_docs: Sequence[str]) -> float | None:
    if not expected_docs:
        return None
    expected = {d.lower() for d in expected_docs}
    for rank, d in enumerate(retrieved_docs, start=1):
        if d.lower() in expected:
            return 1.0 / rank
    return 0.0


def _section_matches(label: str | None, expected: str) -> bool:
    if not label:
        return False
    a, b = label.lower().strip(), expected.lower().strip()
    return a == b or a.endswith("> " + b)


def section_recall_at_k(retrieved_sections: Sequence[str | None], expected: Sequence[str], k: int) -> float | None:
    """Share of expected sections that appear among the top-k retrieved chunks."""
    if not expected:
        return None
    top = list(retrieved_sections[:k])
    return sum(1 for e in set(expected) if any(_section_matches(t, e) for t in top)) / len(set(expected))


def section_precision_at_k(retrieved_sections: Sequence[str | None], expected: Sequence[str], k: int) -> float | None:
    """Share of the top-k retrieved chunks that belong to an expected section (0.0 if nothing was retrieved)."""
    if not expected:
        return None
    top = list(retrieved_sections[:k])
    if not top:
        return 0.0
    return sum(1 for t in top if any(_section_matches(t, e) for e in expected)) / len(top)


def fact_coverage(answer: str, expected_facts: Sequence[str | Sequence[str]]) -> float | None:
    """Share of expected facts present in the answer. A fact may list acceptable variants."""
    if not expected_facts:
        return None
    text = _norm(answer)
    hit = 0
    for fact in expected_facts:
        variants = [fact] if isinstance(fact, str) else list(fact)
        if any(_norm(v) in text for v in variants):
            hit += 1
    return hit / len(expected_facts)


def citation_metrics(cited_docs: Sequence[str], expected_docs: Sequence[str]) -> dict[str, float | None]:
    """precision: share of citations pointing at an expected doc; hit: at least one expected doc cited."""
    if not expected_docs:
        return {"precision": None, "hit": None}
    expected = {d.lower() for d in expected_docs}
    if not cited_docs:
        return {"precision": 0.0, "hit": 0.0}
    good = sum(1 for d in cited_docs if d.lower() in expected)
    return {"precision": good / len(cited_docs), "hit": 1.0 if good else 0.0}


def contains_forbidden(answer: str, forbidden: Sequence[str]) -> list[str]:
    text = _norm(answer)
    return [f for f in forbidden if _norm(f) in text]


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
