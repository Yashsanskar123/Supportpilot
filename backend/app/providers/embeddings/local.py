"""Embedding providers.

* ``SentenceTransformerEmbedder`` - real semantic embeddings, run locally (no API cost).
* ``HashEmbedder`` - deterministic feature-hashing bag-of-words vectors. It captures lexical
  overlap only (NOT semantics). It exists so tests and offline demos run without downloading a
  model, and is never the default.
"""

from __future__ import annotations

import hashlib
import math
import re
import logging
import threading
import time

from app.core.config import Settings, get_settings
from app.core.exceptions import ProviderError
from app.providers.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder(EmbeddingProvider):
    def __init__(self, dim: int = 384):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


class SentenceTransformerEmbedder(EmbeddingProvider):
    def __init__(self, model_name: str, dim: int, batch_size: int = 32):
        self.name = model_name
        self.dim = dim
        self._batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        self._model = SentenceTransformer(self.name)
                    except Exception as exc:  # network failure, missing model, etc.
                        raise ProviderError(
                            f"Could not load embedding model '{self.name}': {exc}. "
                            "Check network access / model name, or set EMBEDDING_PROVIDER=hash "
                            "for offline testing (lexical only, not semantic)."
                        ) from exc
                    actual = self._model.get_sentence_embedding_dimension()
                    if actual != self.dim:
                        self._model = None
                        raise ProviderError(
                            f"Embedding model produces {actual}-d vectors but EMBEDDING_DIM={self.dim}. "
                            "Update EMBEDDING_DIM and re-create the chunks table."
                        )
        return self._model

    @property
    def max_window(self) -> int | None:
        return int(self._load().max_seq_length)  # all-MiniLM-L6-v2: 256 word pieces; longer input is truncated

    def window_tokens(self, text: str) -> int | None:
        return len(self._load().tokenizer(text, add_special_tokens=False)["input_ids"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]


_instance: EmbeddingProvider | None = None
_instance_lock = threading.Lock()


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "hash":
        return HashEmbedder(settings.embedding_dim)
    return SentenceTransformerEmbedder(
        settings.embedding_model, settings.embedding_dim, settings.embedding_batch_size
    )


def get_embedder() -> EmbeddingProvider:
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = build_embedder(get_settings())
    return _instance


def warm_up_embedder() -> float | None:
    """Loads the embedding model now instead of on the first customer message (which would wait several seconds).

    Never raises: a failure is logged and the model is simply loaded on first use, as before.
    Returns the seconds it took, or None if it failed."""
    started = time.perf_counter()
    try:
        get_embedder().embed_query("warm up")
    except Exception as exc:  # network failure, missing model, wrong dimension...
        logger.warning("Embedding model warm-up failed (it will load on first use): %s", exc)
        return None
    took = time.perf_counter() - started
    logger.info("Embedding model ready in %.1fs", took)
    return took


def set_embedder(embedder: EmbeddingProvider | None) -> None:
    """Override the process-wide embedder (used by tests)."""
    global _instance
    _instance = embedder
