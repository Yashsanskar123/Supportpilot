"""Stages 7-8: escalation decision and response delivery."""

from __future__ import annotations

import re

from app.agents.nodes.common import trace
from app.agents.state import AgentDeps, AgentState

_EMERGENCY = re.compile(r"\b(suicid\w*|self[- ]harm|overdose|emergency|injur(y|ed)|allergic reaction|fire)\b", re.IGNORECASE)
_THANKS = re.compile(r"\b(thanks|thank you|thx|cheers|appreciate)\b", re.IGNORECASE)
EMERGENCY_NOTE = " If anyone is in immediate danger, please contact your local emergency services right away."

ESCALATION_REASON_TEXT = {
    "human_request": "Customer asked to speak to a human.",
    "sensitive": "Sensitive or high-risk topic requiring a human decision.",
    "business_rule": "Matched a business-configured escalation rule.",
    "no_answer": "No reliable answer found in the knowledge base.",
    "repeated_failure": "Repeated unsuccessful attempts to answer.",
}


def make_decide_response(deps: AgentDeps):
    def decide_response(state: AgentState) -> dict:
        s = deps.settings
        intent = state.get("classified_intent", "question")
        failed = int(state.get("failed_attempts", 0))
        out: dict = {"escalation_required": False, "failed_attempts": failed}

        def escalate(code: str, detail: str | None = None) -> dict:
            text = s.escalation_message
            if _EMERGENCY.search(state["user_query"]) and code == "sensitive":
                text += EMERGENCY_NOTE
            return {
                "escalation_required": True,
                "escalation_code": code,
                "escalation_reason": detail or ESCALATION_REASON_TEXT.get(code, code),
                "response_type": "escalation",
                "final_response": text,
            }

        if intent in ("human_request", "sensitive"):
            out.update(escalate(state.get("escalation_code") or intent, state.get("intent_reason")))
        elif intent == "smalltalk":
            text = (
                "You're welcome! Is there anything else I can help you with?"
                if _THANKS.search(state["user_query"])
                else f"Hello! I'm {s.assistant_name}. How can I help you today?"
            )
            out.update(response_type="smalltalk", final_response=text)
        elif intent == "out_of_scope":
            out.update(
                response_type="out_of_scope",
                final_response=f"I can only help with questions about {s.business_name}. Is there something about {s.business_name} I can help you with?",
            )
        elif intent == "needs_clarification":
            out.update(response_type="clarification", final_response=state.get("clarifying_question") or "Could you share a few more details?")
        else:
            flags = state.get("draft_flags", {})
            validation = state.get("validation")
            if flags.get("needs_clarification") and (flags.get("clarifying_question") or "").strip():
                out.update(response_type="clarification", final_response=flags["clarifying_question"].strip())
            elif validation and validation["passed"] and flags.get("can_answer"):
                out.update(
                    response_type="answer",
                    final_response=state["generated_answer"],
                    failed_attempts=0,
                    gap_offered=bool(state.get("gap_offered")),
                )
            else:
                # No reliable answer: retrieval was empty/weak, the model declined, or validation rejected the draft.
                # Never deliver an unvalidated or unsupported answer.
                failed += 1
                out["failed_attempts"] = failed
                if failed >= s.max_failed_attempts:
                    detail = "; ".join(validation["issues"]) if validation and validation.get("issues") else None
                    out.update(escalate("repeated_failure", f"{ESCALATION_REASON_TEXT['repeated_failure']} {detail or ''}".strip()))
                else:
                    relevance = state.get("relevance_results", {})
                    if validation and not validation["passed"]:
                        why = "validation_failed"
                    elif relevance.get("sufficient", True):
                        why = "model_declined"  # evidence was found, but the model said it cannot answer from it
                    else:
                        why = relevance.get("reason") or "no_relevant_chunks"
                    out.update(
                        response_type="no_answer",
                        final_response=s.no_answer_message,
                        escalation_reason=f"no_answer:{why}",
                    )
        out["trace"] = trace(state, f"decide:{out.get('response_type')}")
        return out

    return decide_response
