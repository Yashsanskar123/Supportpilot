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
# Numbered items run together on one line in PDF text ("... INR 1,00,000/- 15. Alternative Treatment ...").
_INLINE_ITEM = re.compile(r"(?<=\S)\s+(?=\d{1,2}\.\s+[A-Z])")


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
    return _split_long_items(_line_spans(text))


def _line_spans(text: str) -> list[Span]:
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
            last = spans[-1] if spans else None
            wrapped = (
                not bullet and prose_start is None and last is not None and last.bullet and last.paragraph == paragraph
                and stripped[0].islower() and not last.text.endswith((".", "!", "?", ";", ":"))
            )
            if wrapped:
                spans[-1] = Span(text[last.start : offset + len(line.rstrip())], last.start, True, paragraph)
            elif bullet:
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


def _split_long_items(spans: list[Span]) -> list[Span]:
    """A "bullet" taken from PDF text can be a whole paragraph holding many sentences and several numbered items.
    Left whole, a "not covered" in one item would negate every other item. Such a span is cut into sentences; they
    stay together as their own paragraph, so neighbours inside it can still be read as a pair."""
    out: list[Span] = []
    for number, span in enumerate(spans):
        cuts = sorted({m.span() for rx in (_SENTENCE_BREAK, _INLINE_ITEM) for m in rx.finditer(span.text)})
        if not cuts:
            out.append(span)
            continue
        cursor = 0
        for start, end in [*cuts, (len(span.text), len(span.text))]:
            piece = span.text[cursor:start]
            if piece.strip():
                # A negative id cannot collide with a real paragraph number.
                out.append(Span(piece, span.start + cursor, False, -(number + 1)))
            cursor = max(cursor, end)
    return out


def enclosing_bullet(text: str, sentence: str) -> str | None:
    """The whole bullet line that `sentence` was cut from, or None if it did not come from a bullet."""
    return next((s.text for s in _line_spans(text) if s.bullet and sentence in s.text), None)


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
