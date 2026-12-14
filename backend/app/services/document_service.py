"""Document upload, listing, deletion."""

from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.utils import like_pattern
from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Document, DocumentStatus
from app.rag.parsing import safe_filename, validate_upload


def _upload_dir() -> Path:
    path = Path(get_settings().upload_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_document(db: Session, filename: str, content: bytes) -> Document:
    """Validates and stores an upload. Indexing happens afterwards (see ingestion_service)."""
    settings = get_settings()
    clean_name = safe_filename(filename)
    file_type = validate_upload(clean_name, content, settings.max_upload_bytes)
    digest = hashlib.sha256(content).hexdigest()

    existing = db.scalar(select(Document).where(Document.content_hash == digest))
    if existing is not None:
        raise ConflictError(
            f"This file has already been uploaded as '{existing.filename}'.",
            details={"document_id": str(existing.id)},
        )
    # Stored under a random name: the client-supplied name is never used as a filesystem path.
    stored = _upload_dir() / f"{uuid.uuid4().hex}.{file_type}"
    stored.write_bytes(content)
    doc = Document(
        filename=clean_name,
        stored_path=str(stored),
        file_type=file_type,
        size_bytes=len(content),
        content_hash=digest,
        status=DocumentStatus.UPLOADED.value,
        ingestion_log=[],
    )
    db.add(doc)
    db.commit()
    return doc


def get_document(db: Session, document_id: uuid.UUID) -> Document:
    doc = db.get(Document, document_id)
    if doc is None:
        raise NotFoundError("Document not found.")
    return doc


def list_documents(db: Session, q: str | None = None, status: str | None = None) -> list[Document]:
    stmt = select(Document).order_by(Document.uploaded_at.desc())
    if q:
        like = like_pattern(q)
        stmt = stmt.where(Document.filename.ilike(like, escape="\\"))
    if status:
        stmt = stmt.where(Document.status == status)
    return list(db.scalars(stmt))


def delete_document(db: Session, document_id: uuid.UUID) -> None:
    doc = get_document(db, document_id)
    path = Path(doc.stored_path)
    db.delete(doc)  # chunks (and their embeddings / tsvector) are removed by ON DELETE CASCADE
    db.commit()
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("Could not remove stored file for deleted document")


def count_by_status(db: Session) -> dict[str, int]:
    rows = db.execute(select(Document.status, func.count()).group_by(Document.status)).all()
    return {status: n for status, n in rows}
