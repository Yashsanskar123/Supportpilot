"""Groq (OpenAI-compatible chat completions API)."""

from __future__ import annotations

import httpx

from app.core.exceptions import ProviderError
from app.providers.llm.base import LLMMessage, LLMProvider, LLMResponse, TokenUsage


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
            raise ProviderError("Groq rate limit reached (429). Try again shortly.")
        if r.status_code >= 400:
            # Do not echo the full body: it can contain request content.
            raise ProviderError(f"Groq returned HTTP {r.status_code}.")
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
