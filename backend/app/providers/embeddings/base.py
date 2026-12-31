from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    name: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    # Most embedding models silently ignore everything past a fixed input length. Providers that know theirs report
    # it, so tools can show how much of a passage semantic search can actually "see". None = unknown / unlimited.
    @property
    def max_window(self) -> int | None:
        return None

    def window_tokens(self, text: str) -> int | None:
        """Length of ``text`` in the model's own tokens, or None when the provider cannot tell."""
        return None
