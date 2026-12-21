"""Stage 1: query classification (deterministic rules first, then one structured LLM call)."""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from app.rag.queries import split_compound_question  # noqa: F401  (also imported from here by tests)
from app.agents.context import trim_history
from app.agents.nodes.common import add_usage, trace
from app.agents.prompts.templates import CLASSIFY_SYSTEM, format_history
from app.agents.state import AgentDeps, AgentState
from app.providers.llm import LLMMessage, LLMOutputError

logger = logging.getLogger(__name__)

_PEOPLE = r"(human|person|people|agent|representative|rep|manager|supervisor|someone|somebody|operator|customer\s+service|support|help\s?desk)"
_HUMAN = re.compile(
    # "talk to a human", "speak with someone", "chat with a live agent" (preposition required so the noun
    # "chat assistant" in "is your chat assistant a human?" does not match)
    rf"\b(talk|speak|chat)\s+(to|with)\b.{{0,20}}\b{_PEOPLE}\b"
    # "connect me to customer service", "transfer me to an agent", "hand this over to a manager"
    rf"|\b(connect|transfer|put|pass|hand|route|refer|escalate)\b.{{0,25}}\b(to|with|over\s+to)\b.{{0,15}}\b{_PEOPLE}\b"
    # "I want / need / get me / give me a human"
    r"|\b(want|need|prefer|like|get|give|require|demand|request)\b.{0,25}\b(human|real person|live agent|live person|representative|manager|supervisor)\b"
    # "human agent", "real person", "human please"
    r"|\b(human|live|real)\s+(agent|person|support|representative|being|help)\b"
    r"|^\s*(a\s+)?human(\s+please)?[\s.!?]*$"
    r"|\b(customer\s+service|support)\s+(agent|rep|representative|team|staff)\b"
    r"|\bescalate\b",
    re.IGNORECASE,
)
_SENSITIVE = re.compile(
    r"\b(lawsuit|lawyer|attorney|legal action|sue you|sue the|suing|chargeback|fraud(ulent)?|scam|stolen|"
    r"unauthori[sz]ed (charge|transaction|access)|data breach|hacked|identity theft|gdpr|"
    r"harass(ed|ment)|discriminat\w*|injur(y|ed)|overdose|suicid\w*|self[- ]harm|emergency|"
    r"allergic reaction|fire hazard|unsafe|press|journalist)\b",
    re.IGNORECASE,
)
_AFFIRM = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|ok(ay)?|please|please do|yes please|go ahead|do it|connect me)[\s.!]*$",
    re.IGNORECASE,
)


class Classification(BaseModel):
    intent: Literal["question", "smalltalk", "needs_clarification", "out_of_scope", "human_request", "sensitive"]
    standalone_query: str = ""
    clarifying_question: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    reason: str = ""


def rule_based_intent(query: str, state: AgentState, business_keywords: list[str]) -> tuple[str, str, str] | None:
    """Returns (intent, reason, escalation_code) or None. Deterministic: no LLM cost, no LLM error modes."""
    if _HUMAN.search(query):
        return "human_request", "Customer explicitly asked for a human.", "human_request"
    if state.get("escalation_offered") and _AFFIRM.match(query):
        return "human_request", "Customer accepted the offer to speak to a human.", "human_request"
    if _SENSITIVE.search(query):
        return "sensitive", "Message matches a high-risk topic.", "sensitive"
    lowered = query.lower()
    for kw in business_keywords:
        if kw and kw.lower() in lowered:
            return "sensitive", f"Matches business escalation keyword '{kw}'.", "business_rule"
    return None


MAX_SUB_QUERIES = 3

def _clean_sub_queries(raw: list[str], standalone: str) -> list[str]:
    """Sub-questions only matter when there are at least two distinct ones."""
    seen: list[str] = []
    for q in raw:
        q = " ".join((q or "").split())[:300]
        if q and q.lower() not in {s.lower() for s in seen}:
            seen.append(q)
    return seen[:MAX_SUB_QUERIES] if len(seen) >= 2 else []


def make_classify_query(deps: AgentDeps):
    def classify_query(state: AgentState) -> dict:
        query = state["user_query"]
        rule = rule_based_intent(query, state, list(deps.settings.escalation_keywords or []))
        if rule:
            intent, reason, code = rule
            return {
                "classified_intent": intent,
                "intent_reason": reason,
                "standalone_query": query,
                "escalation_code": code,
                "trace": trace(state, f"classify:rule:{intent}"),
            }

        history = trim_history(state.get("conversation_history", []))
        messages = [
            LLMMessage("system", CLASSIFY_SYSTEM.format(business_name=deps.settings.business_name)),
            LLMMessage(
                "user",
                f"Conversation so far:\n{format_history(history)}\n\nLatest customer message:\n<<<\n{query}\n>>>",
            ),
        ]
        try:
            result, response = deps.llm.complete_json(messages, Classification)
        except LLMOutputError:
            # The model answered but not in schema: fall back to treating it as a normal question.
            logger.warning("Classification output invalid; defaulting to 'question'")
            return {
                "classified_intent": "question",
                "intent_reason": "classifier output invalid; defaulted to question",
                "standalone_query": query,
                "trace": trace(state, "classify:fallback"),
            }
        update = add_usage(state, response)
        intent = result.intent
        code = {"human_request": "human_request", "sensitive": "sensitive"}.get(intent)
        if intent == "needs_clarification" and not (result.clarifying_question or "").strip():
            intent = "question"  # no usable question to ask; try retrieval instead
        standalone = (result.standalone_query or query).strip() or query
        update.update(
            classified_intent=intent,
            intent_reason=result.reason,
            standalone_query=standalone,
            clarifying_question=result.clarifying_question,
            sub_queries=_clean_sub_queries(result.sub_queries, standalone) or split_compound_question(standalone),
            trace=trace(state, f"classify:llm:{intent}"),
        )
        if code:
            update["escalation_code"] = code
        return update

    return classify_query
