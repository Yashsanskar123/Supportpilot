"""Ollama (local models)."""

from __future__ import annotations

import httpx

from app.core.exceptions import ProviderError
from app.providers.llm.base import LLMProvider, LLMResponse, TokenUsage


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _complete(self, messages, *, json_mode, max_tokens, temperature) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except httpx.ConnectError as exc:
            raise ProviderError(
                f"Ollama is not reachable at {self.base_url}. Start it with `ollama serve` "
                "or set OLLAMA_BASE_URL."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderError("Ollama request timed out.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama request failed: {exc.__class__.__name__}.") from exc

        if r.status_code == 404:
            raise ProviderError(f"Ollama model '{self.model}' not found. Run `ollama pull {self.model}`.")
        if r.status_code >= 400:
            raise ProviderError(f"Ollama returned HTTP {r.status_code}.")
        data = r.json()
        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderError("Ollama returned an unexpected response format.") from exc
        usage = None
        if "prompt_eval_count" in data or "eval_count" in data:
            usage = TokenUsage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))
        return LLMResponse(text=text, model=self.model, usage=usage)
