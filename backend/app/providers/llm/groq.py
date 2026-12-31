"""Groq (OpenAI-compatible chat completions API)."""

from __future__ import annotations

import re

import httpx

from app.core.exceptions import ProviderError, RateLimitError
from app.providers.llm.base import LLMMessage, LLMOutputError, LLMProvider, LLMResponse, TokenUsage

# Reasoning tokens count against max_tokens. Without extra room, a small structured call can run out before the
# JSON is written, which Groq reports as HTTP 400 json_validate_failed.
REASONING_HEADROOM_TOKENS = 1000


_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?")


def _parse_duration(text: str) -> float | None:
    """'7m12.5s' -> 432.5, '8.5s' -> 8.5, '250ms' -> 0.25."""
    m = _DURATION.fullmatch(text.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, sec, ms = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + sec + ms / 1000


def parse_rate_limit(headers, body_text: str) -> tuple[float | None, bool]:
    """(seconds to wait, is the per-day quota spent) from a Groq 429 response."""
    retry_after = None
    raw = headers.get("retry-after")
    if raw:
        try:
            retry_after = float(raw)
        except ValueError:
            retry_after = None
    hint = re.search(r"try again in ([0-9hms.]+)", body_text)
    if hint:
        parsed = _parse_duration(hint.group(1).rstrip("."))
        if parsed is not None:
            retry_after = max(retry_after or 0.0, parsed)
    daily = bool(re.search(r"per day|\bTPD\b|\bRPD\b", body_text))
    return retry_after, daily


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, api_key: str, model: str, base_url: str, timeout: float):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _complete(self, messages, *, json_mode, max_tokens, temperature) -> LLMResponse:
        if not self.api_key:
            raise ProviderError("GROQ_API_KEY is not set. Add it to your .env file or switch LLM_PROVIDER=ollama.")
        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if "gpt-oss" in self.model:
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = max_tokens + REASONING_HEADROOM_TOKENS
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError("Groq request timed out.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach Groq: {exc.__class__.__name__}.") from exc

        if r.status_code == 401:
            raise ProviderError("Groq rejected the API key (401). Check GROQ_API_KEY.")
        if r.status_code == 429:
            retry_after, daily = parse_rate_limit(r.headers, r.text)
            raise RateLimitError(
                "Groq daily quota reached (429). It resets within 24 hours, or upgrade the plan / use another model."
                if daily
                else "Groq rate limit reached (429). Try again shortly.",
                retry_after=retry_after,
                daily_limit=daily,
            )
        if r.status_code >= 400:
            # Do not echo the full body: it can contain request content. The short error code is safe.
            try:
                code = str(r.json()["error"]["code"])[:60]
            except (ValueError, KeyError, TypeError):
                code = ""
            if code == "json_validate_failed":
                raise LLMOutputError("Groq could not produce valid JSON (json_validate_failed).")
            raise ProviderError(f"Groq returned HTTP {r.status_code}{f' ({code})' if code else ''}.")
        data = r.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Groq returned an unexpected response format.") from exc
        usage = data.get("usage")
        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            usage=TokenUsage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)) if usage else None,
        )
