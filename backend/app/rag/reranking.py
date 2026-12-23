"""Optional reranking of fused candidates.

* ``bm25``: lexical BM25 (Okapi) computed over the *candidate set*. Cheap and dependency-light, but
  IDF statistics from a small candidate pool are rough, so it mainly rewards exact term matches.
* ``cross_encoder``: a local sentence-transformers CrossEncoder that scores (query, passage) pairs
  jointly. More accurate, but needs a model download and more CPU.

Both only *reorder*; they never add candidates.
"""

from __future__ import annotations

import re
import threading

from app.core.exceptions import ProviderError
from app.rag.types import RetrievedChunk

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def bm25_scores(query: str, texts: list[str]) -> list[float]:
    from rank_bm25 import BM25Okapi

    if not texts:
        return []
    corpus = [tokenize(t) or ["_"] for t in texts]
    bm25 = BM25Okapi(corpus)
    return [float(s) for s in bm25.get_scores(tokenize(query))]


_cross_encoder = None
_ce_lock = threading.Lock()


def _get_cross_encoder(model_name: str):
    global _cross_encoder
    if _cross_encoder is None:
        with _ce_lock:
            if _cross_encoder is None:
                try:
                    from sentence_transformers import CrossEncoder

                    _cross_encoder = CrossEncoder(model_name)
                except Exception as exc:
                    raise ProviderError(f"Could not load reranker model '{model_name}': {exc}") from exc
    return _cross_encoder


def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    method: str = "bm25",
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> list[RetrievedChunk]:
    if len(chunks) < 2:
        return chunks
    texts = [f"{c.section}\n{c.text}" if c.section else c.text for c in chunks]
    if method == "cross_encoder":
        model = _get_cross_encoder(cross_encoder_model)
        scores = [float(s) for s in model.predict([(query, t) for t in texts])]
    else:
        scores = bm25_scores(query, texts)
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = score
    # Stable sort: ties keep their fused (RRF) order.
    return sorted(chunks, key=lambda c: -(c.rerank_score or 0.0))
