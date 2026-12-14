"""Stage 5: grounded answer generation (structured claims)."""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.agents.nodes.common import add_usage, trace
from app.agents.prompts.templates import ANSWER_SYSTEM, format_evidence, format_feedback, format_history
from app.agents.state import AgentDeps, AgentState
from app.providers.llm import LLMMessage, LLMOutputError

logger = logging.getLogger(__name__)


class DraftClaim(BaseModel):
    text: str
    sources: list[int] = Field(default_factory=list)
    basis: Literal["stated", "derived"] = "stated"


class AnswerDraft(BaseModel):
    can_answer: bool = False
    needs_clarification: bool = False
    clarifying_question: str | None = None
    claims: list[DraftClaim] = Field(default_factory=list)
    not_specified: str | None = None
    # Plain-text fallback: a model that ignores the claims schema and writes "text [1]" is parsed into claims.
    answer: str = ""
    used_sources: list[int] = Field(default_factory=list)


def make_generate_answer(deps: AgentDeps):
    def generate_answer(state: AgentState) -> dict:
        s = deps.settings
        extra = f"\nBusiness-specific instructions (lower priority than the rules above):\n{s.system_instructions.strip()}\n" if s.system_instructions.strip() else ""
        system = ANSWER_SYSTEM.format(
            assistant_name=s.assistant_name,
            business_name=s.business_name,
            business_description=s.business_description.strip(),
            language=s.language,
            extra_instructions=extra,
        )
        chunks = state.get("retrieved_chunks", [])
        user = (
            f"Conversation so far:\n{format_history(state.get('conversation_history', []))}\n\n"
            f"Evidence:\n{format_evidence(chunks)}\n\n"
            f"Customer question:\n<<<\n{state.get('standalone_query') or state['user_query']}\n>>>"
        )
        feedback = state.get("validation_feedback")
        if feedback:
            user += f"\n\n{format_feedback(feedback)}"
        attempts = int(state.get("generation_attempts", 0)) + 1
        try:
            draft, response = deps.llm.complete_json(
                [LLMMessage("system", system), LLMMessage("user", user)], AnswerDraft, max_tokens=1200
            )
        except LLMOutputError:
            logger.warning("Answer generation output invalid")
            return {
                "generated_answer": "",
                "draft_claims": [],
                "generation_attempts": attempts,
                "draft_flags": {"can_answer": False, "error": "invalid_model_output"},
                "trace": trace(state, "generate_answer:invalid_output"),
            }
        update = add_usage(state, response)
        update.update(
            generated_answer=draft.answer.strip(),
            draft_claims=[c.model_dump() for c in draft.claims],
            draft_gap=(draft.not_specified or "").strip() or None,
            generation_attempts=attempts,
            draft_flags={
                "can_answer": draft.can_answer,
                "needs_clarification": draft.needs_clarification,
                "clarifying_question": draft.clarifying_question,
                "used_sources": draft.used_sources,
            },
            trace=trace(state, "generate_answer" if attempts == 1 else f"generate_answer:retry{attempts - 1}"),
        )
        return update

    return generate_answer
