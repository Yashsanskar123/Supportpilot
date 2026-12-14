"""Structure-aware chunking.

Strategy
--------
1. Documents arrive as blocks (paragraphs / headings / table text) with page + heading metadata.
2. Blocks are packed greedily into chunks of at most ``chunk_size`` tokens, never splitting inside
   a block unless the block alone is larger than a chunk.
3. Oversized blocks are split at sentence boundaries, and only as a last resort at word boundaries.
4. Consecutive chunks overlap by roughly ``overlap`` tokens, taken from whole trailing sentences or
   blocks so the overlap is readable text, not a mid-word fragment.
5. A chunk never crosses a heading boundary. Each section therefore becomes its own chunk with its
   own section label (long sections are split further), so related-but-different policies (returns vs warranty) are not blended into one evidence block.

Token counting uses a lightweight regex approximation (words + punctuation). It is deterministic,
needs no model download and is close enough for budgeting; it is *not* the LLM's tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.parsing import Block, ParsedDocument

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n")


SECTION_MIN_TOKENS = 1  # every heading starts a new chunk, provided the current chunk holds any body text


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass
class ChunkData:
    index: int
    text: str
    token_count: int
    page_number: int | None
    section: str | None


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text) if p and p.strip()]
    return parts or [text.strip()]


def _split_words(text: str, size: int) -> list[str]:
    words = text.split()
    out, cur, cur_tokens = [], [], 0
    for w in words:
        t = max(1, count_tokens(w))
        if cur and cur_tokens + t > size:
            out.append(" ".join(cur))
            cur, cur_tokens = [], 0
        cur.append(w)
        cur_tokens += t
    if cur:
        out.append(" ".join(cur))
    return out


@dataclass
class _Unit:
    text: str
    tokens: int
    page: int | None
    heading: str | None
    starts_section: bool = False


def _to_units(blocks: list[Block], size: int, split_limit: int) -> list[_Unit]:
    units: list[_Unit] = []
    pending_heading = False
    for block in blocks:
        if block.is_heading:
            # Headings are kept as their own short unit so they lead the chunk that follows.
            units.append(_Unit(block.text, count_tokens(block.text), block.page, block.heading, True))
            pending_heading = True
            continue
        tokens = count_tokens(block.text)
        if tokens <= size:
            units.append(_Unit(block.text, tokens, block.page, block.heading))
        else:
            current, current_tokens = [], 0
            pieces: list[str] = []
            for sentence in _split_sentences(block.text):
                st = count_tokens(sentence)
                if st > split_limit:
                    if current:
                        pieces.append(" ".join(current))
                        current, current_tokens = [], 0
                    pieces.extend(_split_words(sentence, split_limit))
                    continue
                if current and current_tokens + st > split_limit:
                    pieces.append(" ".join(current))
                    current, current_tokens = [], 0
                current.append(sentence)
                current_tokens += st
            if current:
                pieces.append(" ".join(current))
            for piece in pieces:
                units.append(_Unit(piece, count_tokens(piece), block.page, block.heading))
        pending_heading = False
    return units


def chunk_document(parsed: ParsedDocument, chunk_size: int = 700, overlap: int = 100) -> list[ChunkData]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    # Oversized blocks are split a little under the limit, leaving headroom for a carried heading.
    split_limit = max(chunk_size - min(60, chunk_size // 10), 1)
    units = _to_units(parsed.blocks, chunk_size, split_limit)
    chunks: list[ChunkData] = []
    current: list[_Unit] = []
    current_tokens = 0
    min_fill = SECTION_MIN_TOKENS  # a heading flushes the chunk (heading-only buffers are carried forward)

    def emit(buf: list[_Unit]) -> None:
        # Skip chunks that are only headings.
        body = [u for u in buf if not u.starts_section]
        if not body:
            return
        text = "\n\n".join(u.text for u in buf).strip()
        first_body = body[0]
        pages = [u.page for u in body if u.page is not None]
        chunks.append(
            ChunkData(
                index=len(chunks),
                text=text,
                token_count=count_tokens(text),
                page_number=pages[0] if pages else None,
                section=first_body.heading,
            )
        )

    def tail_for_overlap(buf: list[_Unit]) -> list[_Unit]:
        if overlap <= 0:
            return []
        tail: list[_Unit] = []
        total = 0
        for unit in reversed(buf):
            if unit.starts_section:
                break
            if total + unit.tokens > overlap:
                # Take trailing sentences of this unit if it alone is too large.
                if not tail:
                    sentences = _split_sentences(unit.text)
                    acc: list[str] = []
                    acc_tokens = 0
                    for s in reversed(sentences):
                        st = count_tokens(s)
                        if acc_tokens + st > overlap:
                            break
                        acc.insert(0, s)
                        acc_tokens += st
                    if acc:
                        tail.insert(0, _Unit(" ".join(acc), acc_tokens, unit.page, unit.heading))
                break
            tail.insert(0, unit)
            total += unit.tokens
        return tail

    for unit in units:
        crosses_section = unit.starts_section and current_tokens >= min_fill
        if current and (current_tokens + unit.tokens > chunk_size or crosses_section):
            # A heading left dangling at the end belongs to the next chunk, not this one.
            carry: list[_Unit] = []
            while current and current[-1].starts_section:
                carry.insert(0, current.pop())
            emit(current)
            if carry:
                current = carry
            elif crosses_section:
                current = []  # a new section starts clean (no overlap across headings)
            else:
                current = tail_for_overlap(current)
            current_tokens = sum(u.tokens for u in current)
            # Carry/overlap plus a big unit could exceed the budget: drop it (metadata keeps the section).
            if current_tokens + unit.tokens > chunk_size:
                current, current_tokens = [], 0
        current.append(unit)
        current_tokens += unit.tokens
    if current:
        emit(current)
    return chunks
