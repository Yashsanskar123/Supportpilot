"""Load the models at startup so the first customer after a restart does not wait for them."""

from __future__ import annotations

import logging
import time

from app.core.config import get_settings
from app.db.database import get_sessionmaker
from app.providers.embeddings import warm_up_embedder
from app.rag.reranking import _get_cross_encoder
from app.services.settings_service import get_assistant_settings, get_retrieval_config

logger = logging.getLogger(__name__)


def warm_up_reranker() -> float | None:
    """Loads the cross-encoder if the saved settings use one. Never raises (it loads on first use, as before)."""
    try:
        with get_sessionmaker()() as db:
            cfg = get_retrieval_config(get_assistant_settings(db))
        if not (cfg.rerank_enabled and cfg.reranker == "cross_encoder"):
            return None
        started = time.perf_counter()
        _get_cross_encoder(get_settings().reranker_model).predict([("warm up", "warm up")])
        took = time.perf_counter() - started
        logger.info("Reranker model ready in %.1fs", took)
        return took
    except Exception as exc:
        logger.warning("Reranker warm-up failed (it will load on first use): %s", exc)
        return None


def warm_up_models() -> None:
    warm_up_embedder()
    warm_up_reranker()
