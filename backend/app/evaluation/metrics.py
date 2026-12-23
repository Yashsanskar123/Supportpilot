"""Pure metric functions (no I/O) so they can be unit-tested exactly."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "ʻ": "'", "ʼ": "'"}))
    text = re.sub(r"(?<=\d)[,\s]+(?=\d)", "", text)
    text = re.sub(r"\s+%", "%", text)
    text = re.sub(r"[^\w\s'%]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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


def passage_relevance_scores(
    retrieved_passages: Sequence[str],
    expected_evidence: Sequence[Sequence[str]],
    k: int,
) -> dict[str, float | None]:
    """
    Evaluate retrieved passage text against manually annotated gold evidence.

    Each expected_evidence item is one required evidence concept.
    Its strings are acceptable phrase variants.

    Recall: share of evidence concepts found in the top-k passages.
    Precision: share of top-k passages containing at least one gold concept.
    MRR: reciprocal rank of the first passage containing gold evidence.
    """
    if not expected_evidence:
        return {
            "recall": None,
            "precision": None,
            "mrr": None,
        }

    top = list(retrieved_passages[:k])

    normalized_evidence = [
        [_norm(variant) for variant in variants if _norm(variant)]
        for variants in expected_evidence
    ]
    normalized_evidence = [group for group in normalized_evidence if group]

    if not normalized_evidence:
        return {
            "recall": None,
            "precision": None,
            "mrr": None,
        }

    normalized_passages = [_norm(passage) for passage in top]

    evidence_hits = [
        any(
            variant in passage
            for passage in normalized_passages
            for variant in variants
        )
        for variants in normalized_evidence
    ]

    relevant_passages = [
        any(
            variant in passage
            for variants in normalized_evidence
            for variant in variants
        )
        for passage in normalized_passages
    ]

    recall = sum(evidence_hits) / len(evidence_hits)

    precision = (
        sum(relevant_passages) / len(relevant_passages)
        if relevant_passages else 0.0
    )

    mrr = 0.0
    for rank, relevant in enumerate(relevant_passages, start=1):
        if relevant:
            mrr = 1.0 / rank
            break

    return {
        "recall": recall,
        "precision": precision,
        "mrr": mrr,
    }



FACT_MATCH_VERSION = "boundary-v2"  # recorded in each run's config so runs scored differently are not compared blindly

_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
_INFLECTION = r"(?:s|es|ed|ing)?"


def _norm_fact(text: str) -> str:
    """``_norm`` for fact matching. A decimal point is kept as a word character ("3.5" -> "3_5") instead of being
    split into two numbers, so "3" is not found inside "3.5"."""
    return _norm(_DECIMAL_POINT.sub("_", unicodedata.normalize("NFKC", text)))


def fact_in_text(fact: str, normalized_text: str) -> bool:
    """Whether a fact appears as a whole word or number, not as a fragment of another.

    The old plain substring test found "30" in "300", "18" in "2018" and "free" in "carefree". Here the match must
    start at a word boundary. It must end at one too, except that a fact ending in a letter tolerates a plain English
    inflection ("refund" matches "refunds", "refunded"), and a fact ending in a digit may be followed by a unit
    ("30" matches "30C") but not by more digits or a decimal part.
    This is still a lexical check: it cannot tell "is free" from "is not free"; the semantic judge covers that.
    """
    needle = _norm_fact(fact)
    if not needle:
        return False
    if needle[-1].isalpha():
        end = rf"{_INFLECTION}(?!\w)"
    else:  # a number: must not run on into more digits or a decimal ("30" is not in "300" or "30.5"); a unit may follow ("30C")
        end = r"(?![\d_])"
    return re.search(rf"(?<!\w){re.escape(needle)}{end}", normalized_text) is not None


def facts_missing(answer: str, expected_facts: Sequence[str | Sequence[str]]) -> list[str]:
    """The expected facts (first variant, for display) that the answer does not contain."""
    text = _norm_fact(answer)
    missing = []
    for fact in expected_facts:
        variants = [fact] if isinstance(fact, str) else list(fact)
        if not any(fact_in_text(v, text) for v in variants):
            missing.append(variants[0] if variants else "")
    return missing


def fact_coverage(answer: str, expected_facts: Sequence[str | Sequence[str]]) -> float | None:
    """Share of expected facts present in the answer. A fact may list acceptable variants."""
    if not expected_facts:
        return None
    return (len(expected_facts) - len(facts_missing(answer, expected_facts))) / len(expected_facts)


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
