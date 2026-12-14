"""Deterministic scripted LLM for tests and offline demos. Never used unless explicitly installed."""

from __future__ import annotations

from collections.abc import Callable

from app.providers.llm.base import LLMMessage, LLMProvider, LLMResponse, TokenUsage

Handler = Callable[[list[LLMMessage], bool], str]


class MockLLM(LLMProvider):
    """``handler(messages, json_mode) -> text``. Every call is recorded in ``calls``."""

    name = "mock"
    model = "mock-model"

    def __init__(self, handler: Handler | None = None, responses: list[str] | None = None):
        self._handler = handler
        self._queue = list(responses or [])
        self.calls: list[list[LLMMessage]] = []

    def _complete(self, messages, *, json_mode, max_tokens, temperature) -> LLMResponse:
        self.calls.append(messages)
        if self._handler is not None:
            text = self._handler(messages, json_mode)
        elif self._queue:
            text = self._queue.pop(0)
        else:
            raise AssertionError("MockLLM received an unexpected call (no scripted response left)")
        prompt_tokens = sum(len(m.content.split()) for m in messages)
        return LLMResponse(text=text, model=self.model, usage=TokenUsage(prompt_tokens, len(text.split())))
