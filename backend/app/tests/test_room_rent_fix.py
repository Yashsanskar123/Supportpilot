"""Regression: a PDF-style benefit table asked about in the customer's own words."""

from __future__ import annotations

import uuid

import httpx

from app.agents.validation import Claim, validate_draft
from app.providers.llm.base import LLMMessage
from app.providers.llm.groq import GroqProvider
from app.rag.types import RetrievedChunk

TEXT = (
    "Scope of Cover\n1. Room, Board & Nursing Expenses & Service Charges Etc - Up to 1% of the SI\n"
    "per day.\n2. Intensive Care Unit - Up to 2% of the SI per day."
)


def evidence():
    return [RetrievedChunk(uuid.uuid4(), uuid.uuid4(), "policy.pdf", TEXT, 1, None, 60)]


def test_room_rent_paraphrase_reaches_verifier_even_when_the_line_wraps():
    claim = Claim("The daily limit for room rent is up to 1% of the SI per day.", [1])
    assert validate_draft([claim], evidence(), verdicts={0: "explicit"}).passed


def test_wrong_figure_is_still_rejected():
    claim = Claim("The daily limit for room rent is up to 3% of the SI per day.", [1])
    assert not validate_draft([claim], evidence(), verdicts={0: "explicit"}).passed


def test_unanchored_claim_without_a_figure_cannot_be_rescued():
    claim = Claim("Room rent is refunded whenever a customer cancels.", [1])
    assert not validate_draft([claim], evidence(), verdicts={0: "explicit"}).passed


def test_rejected_json_is_retried_with_more_tokens(monkeypatch):
    sent = []

    def fake_post(url, *, json, headers, timeout):
        sent.append(json)
        if len(sent) == 1:
            return httpx.Response(400, json={"error": {"code": "json_validate_failed"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    from pydantic import BaseModel

    class Out(BaseModel):
        ok: bool

    llm = GroqProvider("test-key", "openai/gpt-oss-120b", "https://example.invalid", 5)
    result, _ = llm.complete_json([LLMMessage("user", "hi")], Out, max_tokens=500)
    assert result.ok
    assert [p["max_tokens"] for p in sent] == [1500, 2000]
    assert sent[0]["reasoning_effort"] == "low"
