from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.config import get_settings
from app.core.exceptions import ValidationFailed
from app.db.database import get_db
from app.db.models import Chunk, Document
from app.schemas.common import ChunkPreview, DocumentDetail, DocumentOut
from app.services import document_service as ds
from app.services.ingestion_service import ingest_document, process_document_background

router = APIRouter(prefix="/api/documents", tags=["documents"], dependencies=[Depends(require_admin)])


@router.post("", response_model=DocumentOut, status_code=202)
async def upload_document(background: BackgroundTasks, file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Validates and stores the file, then indexes it in the background (poll the status)."""
    limit = get_settings().max_upload_bytes
    content = await file.read(limit + 1)  # never read more than the limit + 1 byte into memory
    if not file.filename:
        raise ValidationFailed("A filename is required.")
    doc = ds.create_document(db, file.filename, content)
    background.add_task(process_document_background, doc.id)
    return doc


@router.get("", response_model=list[DocumentOut])
def list_documents(q: str | None = Query(None, max_length=100), status: str | None = None, db: Session = Depends(get_db)):
    return ds.list_documents(db, q, status)


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    return ds.get_document(db, document_id)


@router.get("/{document_id}/chunks", response_model=list[ChunkPreview])
def document_chunks(document_id: uuid.UUID, limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    ds.get_document(db, document_id)
    return list(
        db.scalars(select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index).limit(limit))
    )


@router.post("/{document_id}/reindex", response_model=DocumentDetail)
def reindex_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    ds.get_document(db, document_id)
    return ingest_document(db, document_id)


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    ds.delete_document(db, document_id)
