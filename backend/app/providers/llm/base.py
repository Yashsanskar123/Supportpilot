from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.core.exceptions import ProviderError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMMessage:
    role: str  # system | user | assistant
    content: str


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            self.prompt_tokens + other.prompt_tokens, self.completion_tokens + other.completion_tokens
        )


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: TokenUsage | None = None  # None when the provider did not report usage
    latency_ms: float = 0.0
    raw: dict = field(default_factory=dict, repr=False)


class LLMOutputError(ProviderError):
    """The model answered, but not in the required structure."""

    code = "llm_invalid_output"
    status_code = 502


def _extract_json(text: str) -> object:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def _complete(
        self, messages: list[LLMMessage], *, json_mode: bool, max_tokens: int, temperature: float
    ) -> LLMResponse: ...

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        max_tokens: int = 900,
        temperature: float = 0.1,
    ) -> LLMResponse:
        started = time.perf_counter()
        response = self._complete(messages, json_mode=json_mode, max_tokens=max_tokens, temperature=temperature)
        response.latency_ms = (time.perf_counter() - started) * 1000
        return response

    def complete_json(
        self, messages: list[LLMMessage], schema: type[T], *, max_tokens: int = 600
    ) -> tuple[T, LLMResponse]:
        """Structured output: JSON mode + pydantic validation, with one repair retry."""
        try:
            response = self.complete(messages, json_mode=True, max_tokens=max_tokens, temperature=0.0)
        except LLMOutputError:
            logger.warning("Provider rejected the JSON output; retrying once with a larger token budget")
            max_tokens *= 2
            response = self.complete(messages, json_mode=True, max_tokens=max_tokens, temperature=0.0)
        try:
            return schema.model_validate(_extract_json(response.text)), response
        except (json.JSONDecodeError, ValidationError) as first_error:
            logger.warning("Structured output invalid (%s); retrying once", first_error.__class__.__name__)
            repair = messages + [
                LLMMessage("assistant", response.text[:2000]),
                LLMMessage(
                    "user",
                    "That was not valid JSON for the required schema. "
                    "Reply again with ONLY a JSON object matching the schema.",
                ),
            ]
            retry = self.complete(repair, json_mode=True, max_tokens=max_tokens, temperature=0.0)
            retry.usage = (response.usage or TokenUsage()) + (retry.usage or TokenUsage())
            try:
                return schema.model_validate(_extract_json(retry.text)), retry
            except (json.JSONDecodeError, ValidationError) as exc:
                raise LLMOutputError("The model did not return valid structured output.") from exc
