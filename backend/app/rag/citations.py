"""Citation handling.

The answer prompt numbers each evidence chunk [1]..[n]. The model cites by number only. This module
maps those numbers back to the *actual retrieved chunks*, so a citation can never point at a
document that was not retrieved. Markers that do not map to evidence are removed and reported.
"""

from __future__ import annotations

import re

from app.rag.types import Citation, RetrievedChunk

_MARKER = re.compile(r"\[(\d{1,3})\]")
# Other ways models write a citation. All are rewritten to the canonical "[n]" before anything else runs,
# so a marker wrapped in Markdown bold (**[1]**), written [**1**], 【1】, [Source 1] or [1†L3] still works.
_BOLD_AROUND = re.compile(r"[*_]{1,3}\s*(\[\d{1,3}\])\s*[*_]{1,3}")
_BOLD_INSIDE = re.compile(r"\[\s*[*_]{1,3}\s*(\d{1,3})\s*[*_]{1,3}\s*\]")
_ALT_BRACKETS = re.compile(r"[\u3010\[]\s*(?:source|evidence|doc(?:ument)?|ref)?\s*#?\s*(\d{1,3})\s*(?:[\u2020:][^\u3011\]\n]{0,40})?[\u3011\]]", re.IGNORECASE)
_BOLD_SPAN = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_MULTI = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})+)\]")
SNIPPET_CHARS = 280


def normalize_markers(text: str) -> str:
    """Rewrites every supported citation notation to canonical ``[n]`` markers."""
    text = _BOLD_INSIDE.sub(lambda m: f"[{m.group(1)}]", text)
    text = _BOLD_AROUND.sub(lambda m: m.group(1), text)
    text = _ALT_BRACKETS.sub(lambda m: f"[{m.group(1)}]", text)
    return _expand_multi(text)


def strip_markdown(text: str) -> str:
    """Customer-visible answers are plain text: drop bold/code markup the model may add."""
    text = _BOLD_SPAN.sub(lambda m: m.group(1) or m.group(2), text)
    return _CODE_SPAN.sub(lambda m: m.group(1), text)


def _expand_multi(text: str) -> str:
    """Turn "[1, 2]" into "[1][2]" so the single-marker logic applies."""
    return _MULTI.sub(lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text)


def make_snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def build_citation(index: int, chunk: RetrievedChunk, highlights: list[str] | None = None) -> Citation:
    highlights = list(highlights or [])
    return Citation(
        index=index,
        chunk_id=str(chunk.chunk_id),
        document_id=str(chunk.document_id),
        document_name=chunk.document_name,
        page_number=chunk.page_number,
        section=chunk.section,
        snippet=make_snippet(highlights[0] if highlights else chunk.text),
        highlights=highlights,
    )


def extract_citations(
    answer: str, evidence: list[RetrievedChunk]
) -> tuple[str, list[Citation], list[int]]:
    """Returns (answer_without_invalid_markers, citations_for_used_markers, invalid_marker_numbers).

    Citation ``index`` values keep the numbers the model used, which match the evidence numbering
    (1-based position in ``evidence``).
    """
    answer = normalize_markers(strip_markdown(answer))
    valid = range(1, len(evidence) + 1)
    invalid: list[int] = []

    def _strip_invalid(match: re.Match) -> str:
        n = int(match.group(1))
        if n in valid:
            return match.group(0)
        invalid.append(n)
        return ""

    cleaned = _MARKER.sub(_strip_invalid, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    used: list[int] = []
    for m in _MARKER.finditer(cleaned):
        n = int(m.group(1))
        if n not in used:
            used.append(n)
    citations = [build_citation(n, evidence[n - 1]) for n in sorted(used)]
    return cleaned, citations, invalid


def has_citation(answer: str) -> bool:
    return bool(_MARKER.search(normalize_markers(answer)))
