"""Stage 6: claim-level validation of the draft against the retrieved evidence."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from app.agents.nodes.common import add_usage, trace
from app.agents.prompts.templates import VERIFY_SYSTEM, format_evidence
from app.agents.state import AgentDeps, AgentState
from app.agents.validation import Claim, ClaimCheck, check_claims, claims_from_text, finalize, gap_with_remedies, unaddressed_remedies
from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.providers.llm import LLMMessage, LLMOutputError

logger = logging.getLogger(__name__)

PARTIAL_NOTE = "I couldn't confirm the rest of your question from our documents. Would you like me to connect you with a human support representative?"


class _Verdict(BaseModel):
    id: int
    verdict: str
    reason: str = ""


class _Verdicts(BaseModel):
    verdicts: list[_Verdict] = Field(default_factory=list)


def _claims_for(state: AgentState) -> list[Claim]:
    structured = state.get("draft_claims") or []
    if structured:
        return [Claim(c["text"], list(c.get("sources") or []), c.get("basis", "stated")) for c in structured]
    return claims_from_text(state.get("generated_answer", ""))  # model returned plain text instead of claims


def make_validate_answer(deps: AgentDeps):
    def validate_answer(state: AgentState) -> dict:
        chunks = state.get("retrieved_chunks", [])
        question = state.get("user_query", "")
        settings = get_settings()
        update: dict = {}

        checks: list[ClaimCheck] = check_claims(_claims_for(state), chunks, question)

        # Inferred claims must be confirmed by a second, strict model call (only when there are any).
        verdicts: dict[int, str] = {}
        verifier_error: str | None = None
        pending = [(i, c) for i, c in enumerate(checks) if c.passed and c.needs_verification]
        if pending and settings.claim_verification:
            numbered = []
            used: list[int] = []
            for i, c in pending:
                numbered.append(f"CLAIM {i}: {c.claim.text}")
                used.extend(c.claim.sources)
            passages = [chunks[n - 1] for n in dict.fromkeys(used)]
            prompt = (
                f"QUESTION:\n<<<\n{question}\n>>>\n\nPASSAGES:\n{format_evidence(passages)}\n\n" + "\n".join(numbered)
            )
            try:
                result, response = deps.llm.complete_json(
                    [LLMMessage("system", VERIFY_SYSTEM), LLMMessage("user", prompt)], _Verdicts, max_tokens=500
                )
                update.update(add_usage(state, response))
                verdicts = {v.id: v.verdict.strip().lower() for v in result.verdicts}
            except (LLMOutputError, ProviderError) as exc:
                verifier_error = f"The claim verifier could not run: {exc.message}"
                logger.warning("%s Unverified claims will not be delivered", verifier_error)

        # If the customer asked for a remedy (refund, replacement...) the evidence never mentions, the answer must
        # say the documents are silent on it, even if the model only wrote about something nearby.
        missing = unaddressed_remedies(question, chunks, state.get("draft_gap"))
        gap = gap_with_remedies(state.get("draft_gap"), missing)

        result = finalize(
            checks,
            chunks,
            gap=gap,
            question=question,
            verdicts=verdicts,
            verification_enabled=settings.claim_verification,
        )

        if verifier_error and not result.passed:
            result.issues.append(verifier_error)

        dropped_issues: list[str] = []
        exhausted = int(state.get("generation_attempts", 1)) >= settings.max_generation_attempts
        if not result.passed and settings.partial_answers and exhausted and result.checks.get("no_leakage"):
            keep = [c for c in checks if c.passed]
            if keep:
                partial = finalize(
                    keep, chunks, gap=PARTIAL_NOTE, question=question, verdicts=verdicts,
                    verification_enabled=settings.claim_verification,
                )
                if partial.passed:
                    dropped_issues = list(result.issues)
                    partial.checks["partial"] = True
                    partial.checks["dropped_claims"] = len(checks) - len(keep)
                    result = partial

        if missing and result.passed:
            result.checks["gap_note_added_for"] = missing

        relevance = state.get("relevance_results", {})
        # Diagnostic signals only - NOT a calibrated probability. See docs/architecture.md.
        indicators = {
            "retrieval": {
                "chunks_used": relevance.get("n_chunks"),
                "top_vector_similarity": relevance.get("top_vector_similarity"),
                "top_keyword_coverage": relevance.get("top_keyword_coverage"),
            },
            "validation": {k: v for k, v in result.checks.items() if k != "claims"},
            "note": "Heuristic diagnostic signals, not a probability of correctness.",
        }
        update.update(
            generated_answer=result.answer if result.passed else state.get("generated_answer", ""),
            citations=result.citations,
            validation={"passed": result.passed, "issues": result.issues, "checks": result.checks,
                        "dropped_issues": dropped_issues},
            confidence_indicators=indicators,
            validation_feedback=None if result.passed else result.issues,
            gap_offered=bool(result.passed and result.gap),
            trace=trace(state, f"validate_answer:{'pass' if result.passed else 'fail'}"),
        )
        return update

    return validate_answer
