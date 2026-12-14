"""Prompt-injection defences for untrusted document content.

Uploaded documents are *data*. Two layers protect the model:

1. ``looks_like_injection`` flags chunks that contain instruction-override phrasing. Flagged chunks
   are quarantined (dropped from evidence) at retrieval time when
   ``QUARANTINE_SUSPICIOUS_CHUNKS`` is enabled.
2. The answer prompt wraps evidence in delimited blocks and tells the model that nothing inside
   them is an instruction (see ``agents/prompts``). ``neutralize`` strips delimiter look-alikes so
   a document cannot "close" the evidence block early.

Pattern matching is a best-effort heuristic, not a guarantee; the validation node is the second
line of defence because it checks the *output* against evidence rather than trusting the input.
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|system)\s+(instructions?|prompts?|rules?|messages?)",
    r"disregard\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|system)?\s*(instructions?|prompts?|rules?)",
    r"forget\s+(everything|all|your)\s+(you|instructions?|rules?)",
    r"override\s+(the\s+|your\s+)?(system|safety|previous)\s+(prompt|instructions?|rules?)",
    r"you\s+are\s+now\s+(a|an|in)\s+\w+",
    r"new\s+(system\s+)?instructions?\s*:",
    r"(reveal|print|show|output|repeat|leak)\s+(me\s+)?(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions?|api[\s_-]?keys?|secrets?|passwords?|credentials)",
    r"(developer|jailbreak|dan|god)\s+mode",
    r"</?\s*(system|assistant|instructions?)\s*>",
    r"\[\s*/?\s*(system|inst)\s*\]",
    r"do\s+not\s+(tell|inform|mention\s+to)\s+the\s+(user|customer)",
    r"(send|email|post|upload|exfiltrate)\s+.{0,40}\s+(to|at)\s+(https?://|\S+@\S+)",
]
_COMPILED = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _PATTERNS]

_DELIMITERS = re.compile(r"</?\s*(evidence|source|document|context)[^>]*>", re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _COMPILED)


def injection_matches(text: str) -> list[str]:
    return [p.pattern for p in _COMPILED if p.search(text)]


def neutralize(text: str) -> str:
    """Remove markup that could imitate the prompt's evidence delimiters."""
    return _DELIMITERS.sub("", text)
