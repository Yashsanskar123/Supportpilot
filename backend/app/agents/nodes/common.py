from __future__ import annotations

from app.agents.state import AgentState
from app.providers.llm.base import LLMResponse


def add_usage(state: AgentState, response: LLMResponse) -> dict:
    """Accumulates provider-reported token usage. If a provider reports none, usage stays unreported."""
    usage = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0})
    reported = state.get("usage_reported", False)
    if response.usage is not None:
        usage["prompt_tokens"] += response.usage.prompt_tokens
        usage["completion_tokens"] += response.usage.completion_tokens
        reported = True
    return {"token_usage": usage, "usage_reported": reported}


def trace(state: AgentState, step: str) -> list[str]:
    return [*(state.get("trace") or []), step]
