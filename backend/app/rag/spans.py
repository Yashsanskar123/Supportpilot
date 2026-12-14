"""Sentence-level spans of a chunk.

Claim validation and citation highlighting both need to ask "which *sentence* of this passage supports
this claim?". A chunk is therefore split into spans: one per bullet / list item and one per sentence of
prose. Every span's ``text`` is an exact substring of the chunk, so the UI can highlight it verbatim.

Why not compare a claim with the whole chunk? Because a chunk can hold several policies. A claim that
mixes two of them ("liquid damage ... no refund") has all its words somewhere in the chunk, yet no single
sentence says it. Anchoring claims to one sentence (or two adjacent prose sentences) is what exposes that.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_BULLET = re.compile(r"^\s*(?:[-*•●]|\d+[.)])\s+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[₹$])")


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    bullet: bool
    paragraph: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def split_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    paragraph = 0
    prose_start: int | None = None
    prose_end = 0

    def flush_prose() -> None:
        nonlocal prose_start
        if prose_start is None:
            return
        block = text[prose_start:prose_end]
        cursor = 0
        for m in _SENTENCE_BREAK.finditer(block):
            piece = block[cursor : m.start()]
            if piece.strip():
                spans.append(Span(piece, prose_start + cursor, False, paragraph))
            cursor = m.end()
        tail = block[cursor:]
        if tail.strip():
            spans.append(Span(tail, prose_start + cursor, False, paragraph))
        prose_start = None

    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            flush_prose()
            paragraph += 1
        else:
            bullet = _BULLET.match(line)
            if bullet:
                flush_prose()
                body = line[bullet.end() :].rstrip()
                spans.append(Span(body, offset + bullet.end(), True, paragraph))
            else:
                if prose_start is None:
                    prose_start = offset + (len(line) - len(line.lstrip()))
                prose_end = offset + len(line.rstrip())
        offset += len(line) + 1
    flush_prose()
    return spans


def candidate_spans(text: str) -> list[str]:
    """Texts a claim may be anchored to: each span, plus two adjacent sentences of the same prose paragraph.

    Adjacent *bullets* are never merged: list items are independent facts, so a claim cannot be stitched
    together from two of them.
    """
    spans = split_spans(text)
    out = [s.text for s in spans]
    for a, b in zip(spans, spans[1:]):
        if not a.bullet and not b.bullet and a.paragraph == b.paragraph:
            out.append(text[a.start : b.end])
    return out
