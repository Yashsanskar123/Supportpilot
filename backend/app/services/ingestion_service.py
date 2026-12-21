"""Ingestion pipeline: parse -> normalise -> chunk -> embed -> index, with status tracking."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.db.database import get_sessionmaker
from app.db.models import Document, DocumentStatus
from app.providers.embeddings import EmbeddingProvider, get_embedder
from app.rag.chunking import chunk_document
from app.rag.indexing import index_chunks
from app.rag.parsing import parse_document
from app.rag.safety import looks_like_injection

logger = logging.getLogger(__name__)


def _log(doc: Document, step: str, message: str) -> None:
    entry = {"at": datetime.now(timezone.utc).isoformat(), "step": step, "message": message}
    doc.ingestion_log = [*(doc.ingestion_log or []), entry]  # reassign so JSONB change is detected


def ingest_document(
    db: Session,
    document_id: uuid.UUID,
    embedder: EmbeddingProvider | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> Document:
    settings = get_settings()
    embedder = embedder or get_embedder()
    doc = db.get(Document, document_id)
    if doc is None:
        raise ValueError("document not found")

    doc.status = DocumentStatus.PROCESSING.value
    doc.error_message = None
    doc.ingestion_log = []
    _log(doc, "start", "Processing started")
    db.commit()

    try:
        content = Path(doc.stored_path).read_bytes()
        parsed = parse_document(doc.file_type, content)
        doc.page_count = parsed.page_count
        _log(doc, "parse", f"Extracted {len(parsed.blocks)} text blocks" + (f" from {parsed.page_count} pages" if parsed.page_count else ""))
        for warning in parsed.warnings:
            _log(doc, "warning", warning)

        chunks = chunk_document(
            parsed, chunk_size or settings.chunk_size_tokens, overlap if overlap is not None else settings.chunk_overlap_tokens
        )
        if not chunks:
            raise AppError("No indexable text was produced from this document.")
        _log(doc, "chunk", f"Created {len(chunks)} chunks")

        flagged = sum(1 for c in chunks if looks_like_injection(c.text))
        if flagged:
            _log(doc, "warning", f"{flagged} chunk(s) contain instruction-like text and will be excluded from answers.")

        n = index_chunks(db, doc.id, chunks, embedder)
        doc.chunk_count = n
        doc.embedding_model = embedder.name
        doc.status = DocumentStatus.INDEXED.value
        doc.indexed_at = datetime.now(timezone.utc)
        _log(doc, "index", f"Embedded and indexed {n} chunks with {embedder.name}")
        db.commit()
    except Exception as exc:
        db.rollback()
        doc = db.get(Document, document_id)
        if doc is None:  # deleted while processing
            return doc  # type: ignore[return-value]
        # AppError messages are written for users; anything else is logged and reported generically.
        if isinstance(exc, AppError):
            message = exc.message
        else:
            logger.exception("Ingestion failed for document %s", document_id)
            message = f"Unexpected error while processing ({exc.__class__.__name__})."
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = message[:1000]
        doc.chunk_count = 0
        _log(doc, "error", message[:1000])
        db.commit()
    return doc


def recover_interrupted_documents(db: Session) -> int:
    """Indexing runs as an in-process background task, so a restart abandons it and the document would stay
    'processing' forever. Called once at startup (single worker): mark those documents failed so the dashboard
    shows a Re-index button instead of a spinner that never ends."""
    stuck = list(
        db.scalars(
            select(Document).where(
                Document.status.in_([DocumentStatus.PROCESSING.value, DocumentStatus.UPLOADED.value])
            )
        )
    )
    for doc in stuck:
        message = "Indexing was interrupted by a server restart. Click Re-index to try again."
        doc.status = DocumentStatus.FAILED.value
        doc.error_message = message
        doc.chunk_count = 0
        _log(doc, "error", message)
    if stuck:
        db.commit()
    return len(stuck)


def process_document_background(document_id: uuid.UUID) -> None:
    """Entry point for FastAPI background tasks: uses its own session."""
    with get_sessionmaker()() as db:
        ingest_document(db, document_id)
