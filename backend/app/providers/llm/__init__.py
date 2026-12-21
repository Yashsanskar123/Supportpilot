from __future__ import annotations

import threading

from app.core.config import Settings, get_settings
from app.providers.llm.base import LLMMessage, LLMOutputError, LLMProvider, LLMResponse, TokenUsage
from app.providers.llm.groq import GroqProvider
from app.providers.llm.mock import MockLLM
from app.providers.llm.ollama import OllamaProvider
from app.providers.llm.throttle import ThrottledLLM

__all__ = [
    "GroqProvider",
    "LLMMessage",
    "LLMOutputError",
    "LLMProvider",
    "LLMResponse",
    "MockLLM",
    "OllamaProvider",
    "ThrottledLLM",
    "TokenUsage",
    "build_llm",
    "get_llm",
    "set_llm",
]

_override: LLMProvider | None = None
_lock = threading.Lock()


def build_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "ollama":
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model, settings.llm_timeout_seconds)
    return GroqProvider(
        settings.groq_api_key, settings.groq_model, settings.groq_base_url, settings.llm_timeout_seconds
    )


def get_llm() -> LLMProvider:
    """The configured provider. Cheap to build; missing credentials surface as a clear error on first use."""
    with _lock:
        if _override is not None:
            return _override
    return build_llm(get_settings())


def get_chat_llm() -> LLMProvider:
    """Provider for live customer chat: a rate-limited remote model gets a SHORT retry (a few seconds, then give up
    so the customer is never left waiting). No pacing: evaluation paces itself, chat answers one customer."""
    llm = get_llm()
    if llm.name != "groq" or isinstance(llm, ThrottledLLM):
        return llm
    return ThrottledLLM(llm, max_retries=2, max_single_wait_s=10.0)


def set_llm(provider: LLMProvider | None) -> None:
    """Install a provider for the whole process (tests). Pass None to restore the configured one."""
    global _override
    with _lock:
        _override = provider
