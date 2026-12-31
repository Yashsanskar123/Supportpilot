"""Claim-level answer validation (deterministic; an optional LLM verifier handles inferred claims).

The model does not write free text with sprinkled citations. It returns a list of **claims**, each with the
evidence passages it relies on. Every claim is then checked on its own:

1. sources      - at least one source number that exists in the retrieved evidence.
2. anchoring    - the claim must be supported by ONE sentence (or two adjacent prose sentences) of a cited
                  passage, not by words scattered across a passage or across several passages. This is what
                  stops "liquid damage is not covered by warranty" + "refunds take 5-7 days" from becoming
                  "no refund for liquid damage". The sentence's section heading counts as context.
3. numbers      - every figure in the claim appears in the anchoring sentence (or in the customer's question).
4. polarity     - a "stated" claim and its sentence agree on negation ("not covered" vs "covered").
5. inference    - claims marked "derived" must also be confirmed by a verifier (see ``agents.nodes.validate``).

The customer-visible answer is then *composed from the claims that passed*, with canonical ``[n]`` markers
numbered by first appearance. Citation markers can therefore never be malformed, and each citation carries
the exact sentence that supports it.

These are heuristics: they catch unsupported figures, cross-policy conflation, forged citations and wholesale
fabrication, but cannot prove that every sentence is entailed. See docs/architecture.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.rag.citations import build_citation, normalize_markers, strip_markdown
from app.rag.reranking import tokenize
from app.rag.spans import candidate_spans, enclosing_bullet, split_spans
from app.rag.types import Citation, RetrievedChunk

MIN_CLAIM_COVERAGE = 0.6  # share of a stated claim's content words found in its anchoring sentence
MIN_DERIVED_COVERAGE = 0.4  # looser anchor for inferred claims, which the verifier must additionally confirm
MAX_GAP_CHARS = 400
MIN_CLAIM_TERMS = 2  # a claim needs at least this many content words (or a figure); a bare heading is not a statement
FILLER_MAX_TERMS = 2  # an uncited fragment with this few content words is chit-chat, not a claim

_MARKER = re.compile(r"\[(\d{1,3})\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|without|none|neither|nor|excluded|excludes|ineligible|unable)\b|n['’]t\b", re.IGNORECASE
)
# Words that mark a list or heading as an EXCLUSIONS list. Deliberately NOT the generic negation words: "not" and "no"
# appear every few lines in a policy, and treating any of them as "this is an exclusions list" lets a false
# "X is excluded" claim pass.
_EXCLUSION_MARKER = re.compile(
    r"\b(?:exclusions?|excluded|excludes|not covered|not payable|not admissible|not eligible|(?:shall|will) not be liable)\b",
    re.IGNORECASE,
)
# A sentence that states an amount, limit or coverage is a benefit, not an exclusion-list item.
_COVERAGE_CUE = re.compile(
    r"\b(?:up\s*to|upto|limit(?:ed)?\s+(?:to|of)|reimburs\w*|payable|covered|covers?|sum insured)\b|%|\b(?:INR|Rs\.?|₹)",
    re.IGNORECASE,
)
EXCLUSION_LOOKBACK_CHARS = 250
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "twenty": "20", "thirty": "30", "sixty": "60",
    "ninety": "90",
}
_STOP = frozenset(
    """that this with from have will your you our are can not but they their there been were would
    could should about which what when where also than then them into more some such only other
    these those very just like please thank thanks sorry help does done make made any all""".split()
)
_LEAK = re.compile(
    r"(<\s*/?\s*evidence|system prompt|my instructions|api[\s_-]?key|gsk_[A-Za-z0-9]{8,})", re.IGNORECASE
)


# ------------------------------------------------------------------------------------------ data types
@dataclass
class Claim:
    text: str
    sources: list[int]  # evidence numbers (1-based positions in the evidence list)
    basis: str = "stated"  # "stated": written in the passage; "derived": a direct consequence of it


@dataclass
class ClaimCheck:
    claim: Claim
    passed: bool = True
    issues: list[str] = field(default_factory=list)
    coverage: float = 0.0
    anchor_source: int | None = None
    anchor_span: str | None = None
    supporting: dict[int, str] = field(default_factory=dict)  # evidence number -> supporting sentence
    needs_verification: bool = False
    verdict: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.claim.text,
            "basis": self.claim.basis,
            "sources": self.claim.sources,
            "passed": self.passed,
            "issues": self.issues,
            "coverage": round(self.coverage, 3),
            "supporting_sentence": self.anchor_span,
            "verifier": self.verdict,
        }


@dataclass
class ValidationResult:
    passed: bool
    answer: str
    citations: list[Citation] = field(default_factory=list)
    checks: dict[str, object] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    claim_checks: list[ClaimCheck] = field(default_factory=list)
    gap: str | None = None


# --------------------------------------------------------------------------------------- text helpers
def _canon(number: str) -> str:
    """Canonical numeric form so "75", "75.00" and "1,200" / "1200" compare equal."""
    raw = number.replace(",", "")
    try:
        return f"{float(raw):g}"
    except ValueError:
        return raw


def _numbers(text: str) -> set[str]:
    text = _MARKER.sub("", text)
    found = {_canon(n) for n in _NUMBER.findall(text)}
    found |= {_NUMBER_WORDS[w] for w in tokenize(text) if w in _NUMBER_WORDS}
    return found


def _content_prefixes(text: str) -> set[str]:
    return {
        t[:5]
        for t in tokenize(_MARKER.sub("", text))
        if len(t) > 3 and t not in _STOP and not t.isdigit() and t not in _NUMBER_WORDS
    }


def _clean(text: str) -> str:
    text = normalize_markers(strip_markdown(text))
    text = re.sub(r"\s+", " ", _MARKER.sub("", text)).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)  # a removed marker must not leave "delivery ."


def _heading_terms(chunk: RetrievedChunk) -> set[str]:
    return _content_prefixes(chunk.section or "")


def _plain(text: str) -> str:
    return " ".join(tokenize(text))


def _is_heading(claim_text: str, chunk: RetrievedChunk) -> bool:
    """True when the "claim" is just the title of the section it cites (e.g. "Return policy")."""
    parts = [_plain(p) for p in (chunk.section or "").split(">")]
    return _plain(claim_text) in {p for p in parts if p}


def _coverage(claim_terms: set[str], span: str, context: set[str]) -> float:
    if not claim_terms:
        return 1.0
    return len(claim_terms & (_content_prefixes(span) | context)) / len(claim_terms)


# ---------------------------------------------------------------------------------- legacy text parsing
def claims_from_text(answer: str) -> list[Claim]:
    """Turns free text with ``[n]`` markers into claims (one per sentence/bullet).

    Used when a model returns a plain ``answer`` instead of structured claims. Uncited fragments that are
    pure chit-chat ("Hope that helps!") are dropped; any other uncited sentence stays and will fail validation.
    """
    text = normalize_markers(strip_markdown(answer or ""))
    claims: list[Claim] = []
    for span in split_spans(text):
        sources = list(dict.fromkeys(int(n) for n in _MARKER.findall(span.text)))
        body = _clean(span.text)
        if not body:
            continue
        if not sources and len(_content_prefixes(body)) <= FILLER_MAX_TERMS and not _numbers(body):
            continue
        claims.append(Claim(body, sources, "stated"))
    return claims


def _in_exclusion_list(chunk: RetrievedChunk, sentence: str) -> bool:
    """True when ``sentence`` is an item of an exclusions list whose heading is not part of the sentence.

    PDFs split "Exclusions" from its numbered items, so "6. Treatment outside India" reaches us without any
    negation word. The list context is taken from the chunk's heading, or from an exclusion marker (not any
    negation word) in the text just before the sentence. A sentence that states an amount or a coverage limit is
    a benefit and never counts."""
    if _COVERAGE_CUE.search(sentence) and not _EXCLUSION_MARKER.search(sentence):
        return False
    # Exclusion items are often bare ("6. Treatment outside India.") and the "not covered" sits elsewhere on the
    # same list line. Benefits that state an amount have already returned above, so they are not affected.
    line = enclosing_bullet(chunk.text or "", sentence)
    if line and _NEGATION.search(line):
        return True
    if chunk.section and _EXCLUSION_MARKER.search(chunk.section):
        return True
    words = sentence.split()
    if not words:
        return False
    located = re.search(r"\s+".join(re.escape(w) for w in words), chunk.text or "")
    if located is None:
        return False
    before = chunk.text[max(0, located.start() - EXCLUSION_LOOKBACK_CHARS):located.start()]
    return bool(_EXCLUSION_MARKER.search(before))


def _figure_anchor(
    terms: set[str], figures: set[str], sources: list[int], evidence: list[RetrievedChunk]
) -> tuple[float, int, str] | None:
    """The cited sentence that holds every figure of the claim and shares the most words with it, or None."""
    if not figures:
        return None
    found: list[tuple[float, int, str]] = []
    for n in sources:
        context = _heading_terms(evidence[n - 1])
        for span in candidate_spans(evidence[n - 1].text):
            cov = _coverage(terms, span, context)
            if cov > 0 and figures <= _numbers(span):
                found.append((cov, n, span))
    return max(found, key=lambda f: (f[0], -len(f[2])), default=None)


# ------------------------------------------------------------------------------------ claim checking
def check_claims(claims: list[Claim], evidence: list[RetrievedChunk], question: str = "") -> list[ClaimCheck]:
    """Deterministic per-claim checks. Does not call any model."""
    question_numbers = _numbers(question)
    checks: list[ClaimCheck] = []
    for claim in claims:
        text = _clean(claim.text)
        valid = [n for n in dict.fromkeys(claim.sources) if 1 <= n <= len(evidence)]
        check = ClaimCheck(Claim(text, valid, "derived" if claim.basis == "derived" else "stated"))
        checks.append(check)
        if not text:
            check.passed = False
            check.issues.append("Empty claim.")
            continue
        if not valid:
            check.passed = False
            check.issues.append("Claim cites no retrieved passage.")
            continue

        terms = _content_prefixes(text)
        claim_numbers = _numbers(text)
        if len(terms) < MIN_CLAIM_TERMS and not claim_numbers:
            check.passed = False
            check.issues.append("Too short to be a factual statement.")
            continue
        if all(_is_heading(text, evidence[n - 1]) for n in valid):
            check.passed = False
            check.issues.append("A section heading is not a statement.")
            continue
        derived = check.claim.basis == "derived"
        floor = MIN_DERIVED_COVERAGE if derived else MIN_CLAIM_COVERAGE

        best: tuple[float, int, str] | None = None
        for n in valid:
            chunk = evidence[n - 1]
            context = _heading_terms(chunk)
            top: tuple[float, str] | None = None
            for span in candidate_spans(chunk.text):
                cov = _coverage(terms, span, context)
                # Prefer higher coverage; on ties prefer the shorter, more specific sentence.
                if top is None or cov > top[0] or (cov == top[0] and len(span) < len(top[1])):
                    top = (cov, span)
            if top is None:
                continue
            if top[0] >= floor:
                check.supporting[n] = top[1]
            if best is None or top[0] > best[0]:
                best = (top[0], n, top[1])

        if best is None:
            check.passed = False
            check.issues.append("Cited passages are empty.")
            continue
        check.coverage, check.anchor_source, check.anchor_span = best

        # Low word overlap alone does not prove a claim wrong ("daily room rent limit" for "Room, Board & Nursing
        # ... up to 1% per day"). Such a claim goes to the verifier ONLY when a cited sentence carries all of its
        # figures and shares at least one of its words. Without that anchor it is rejected here, so a model call
        # can never rescue a claim stitched together from different policies.
        low_lexical_coverage = check.coverage < floor
        if low_lexical_coverage:
            anchor = _figure_anchor(terms, claim_numbers, valid, evidence)
            if anchor is not None:
                check.coverage, check.anchor_source, check.anchor_span = best = anchor
                check.supporting[best[1]] = best[2]
            elif claim_numbers <= _numbers(best[2]) | question_numbers:  # else the figure check below says why
                check.passed = False
                check.issues.append(f"This could not be verified: no one sentence of the cited passage says it (word overlap {check.coverage:.0%}).")
                continue

        missing = sorted(n for n in claim_numbers if n not in _numbers(best[2]) | question_numbers)
        if missing:
            check.passed = False
            check.issues.append(f"Figures not in the supporting sentence: {', '.join(missing)}.")
            continue

        chunk = evidence[best[1] - 1]
        support_has_negation = bool(_NEGATION.search(best[2])) or _in_exclusion_list(chunk, best[2])
        if not derived and bool(_NEGATION.search(text)) != support_has_negation:
            check.passed = False
            check.issues.append("The claim and its supporting sentence disagree on negation.")
            continue

        check.needs_verification = derived or low_lexical_coverage
    return checks


# ------------------------------------------------------------------------------------------ finalize
def _display_marker_text(text: str, numbers: list[int]) -> str:
    marks = "".join(f"[{n}]" for n in numbers)
    if text and text[-1] in ".!?":
        return f"{text[:-1]} {marks}{text[-1]}"
    return f"{text} {marks}"


# (stem found in the question/evidence, how it reads in a sentence)
_REMEDIES = (
    ("refund", "a refund"), ("replac", "a replacement"), ("exchang", "an exchange"), ("compensat", "compensation"),
    ("reimburs", "reimbursement"), ("discount", "a discount"), ("waiv", "a fee waiver"),
)


def unaddressed_remedies(question: str, evidence: list[RetrievedChunk], gap: str | None = None) -> list[str]:
    """Remedies the customer asked for (a refund, a replacement...) that NOTHING in the retrieved evidence mentions.

    An answer that talks about something nearby (an exclusion, a policy) without saying the documents are silent on
    the remedy itself can read as a "no" or a "yes" the documents never gave. Pure text matching on the evidence:
    if the passages never use the word, the documents did not address it."""
    q = (question or "").lower()
    ev = " ".join(c.text for c in evidence).lower()
    g = (gap or "").lower()
    return [phrase for stem, phrase in _REMEDIES if stem in q and stem not in ev and stem not in g]


def gap_with_remedies(gap: str | None, missing: list[str]) -> str | None:
    """Adds 'our documents do not say whether X is available' for each remedy in `missing`, before any hand-over offer."""
    if not missing:
        return gap
    what = " or ".join(missing)
    note = f"Our documents do not say whether {what} {'is' if len(missing) == 1 else 'are'} available."
    if gap:
        return f"{note} {gap}"
    return f"{note} Would you like me to connect you with a human support representative?"


def finalize(
    checks: list[ClaimCheck],
    evidence: list[RetrievedChunk],
    *,
    gap: str | None = None,
    question: str = "",
    verdicts: dict[int, str] | None = None,
    verification_enabled: bool = True,
) -> ValidationResult:
    """Applies verifier verdicts, then composes the answer text and citations from the passing claims."""
    issues: list[str] = []
    verdicts = verdicts or {}
    for i, check in enumerate(checks):
        if not (check.passed and check.needs_verification):
            continue
        verdict = verdicts.get(i)
        check.verdict = verdict
        if not verification_enabled:
            check.passed = False
            check.issues.append("Inferred claims are not allowed because claim verification is disabled.")
        elif verdict not in ("explicit", "entailed"):
            check.passed = False
            check.issues.append(
                "The inference could not be verified from the passage." if verdict is None
                else "The passage does not establish this conclusion; it is not stated and not a direct consequence."
            )

    gap_text = _clean(gap or "") or None
    gap_issues: list[str] = []
    if gap_text:
        if len(gap_text) > MAX_GAP_CHARS:
            gap_issues.append("The 'not specified' note is too long.")
        extra = sorted(n for n in _numbers(gap_text) if n not in _numbers(question))
        if extra:
            gap_issues.append(f"The 'not specified' note contains figures that no document supports: {', '.join(extra)}.")

    failed = [c for c in checks if not c.passed]
    for c in failed:
        issues.append(f"“{c.claim.text}” — {' '.join(c.issues)}")
    issues.extend(gap_issues)

    all_text = " ".join([c.claim.text for c in checks] + ([gap_text] if gap_text else []))
    leaked = bool(_LEAK.search(all_text))
    if leaked:
        issues.append("Answer contains internal prompt/secret-like content.")

    passing = [c for c in checks if c.passed]
    if not checks:
        issues.append("Answer contains no claims.")

    checks_summary: dict[str, object] = {
        "claims_checked": len(checks),
        "claims_failed": len(failed),
        "has_valid_citation": any(c.claim.sources for c in passing),
        "min_claim_coverage": MIN_CLAIM_COVERAGE,
        "no_leakage": not leaked,
        "claims": [c.to_dict() for c in checks],
    }
    result = ValidationResult(
        passed=not issues, answer="", checks=checks_summary, issues=issues, claim_checks=checks, gap=gap_text
    )
    if not result.passed:
        return result

    # Compose: number citations by first appearance so they are stable, contiguous and in reading order.
    display: dict[int, int] = {}
    highlights: dict[int, list[str]] = {}
    sentences: list[str] = []
    for c in passing:
        shown = [n for n in c.claim.sources if n in c.supporting] or ([c.anchor_source] if c.anchor_source else [])
        numbers: list[int] = []
        for n in shown:
            display.setdefault(n, len(display) + 1)
            numbers.append(display[n])
            span = c.supporting.get(n) or c.anchor_span
            if span and span not in highlights.setdefault(n, []):
                highlights[n].append(span)
        sentences.append(_display_marker_text(c.claim.text, sorted(set(numbers))))
    body = " ".join(sentences)
    result.answer = f"{body}\n\n{gap_text}" if gap_text else body
    result.citations = [
        build_citation(shown_no, evidence[n - 1], highlights.get(n))
        for n, shown_no in sorted(display.items(), key=lambda kv: kv[1])
    ]
    return result


def validate_draft(
    claims: list[Claim],
    evidence: list[RetrievedChunk],
    *,
    gap: str | None = None,
    question: str = "",
    verdicts: dict[int, str] | None = None,
    verification_enabled: bool = True,
) -> ValidationResult:
    checks = check_claims(claims, evidence, question)
    return finalize(checks, evidence, gap=gap, question=question, verdicts=verdicts, verification_enabled=verification_enabled)


def validate_answer(answer: str, evidence: list[RetrievedChunk], question: str = "") -> ValidationResult:
    """Validates a plain-text answer with ``[n]`` markers (parsed into claims first)."""
    return validate_draft(claims_from_text(answer), evidence, question=question)
