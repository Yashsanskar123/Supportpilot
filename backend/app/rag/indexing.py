"""Embedding + persistence of chunks."""

from __future__ import annotations

import uuid

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import Chunk
from app.providers.embeddings import EmbeddingProvider
from app.rag.chunking import ChunkData


def index_chunks(
    db: Session,
    document_id: uuid.UUID,
    chunks: list[ChunkData],
    embedder: EmbeddingProvider,
    batch_size: int = 64,
) -> int:
    """Embeds and stores chunks. The generated ``tsv`` column provides the keyword index."""
    db.execute(delete(Chunk).where(Chunk.document_id == document_id))  # idempotent re-indexing
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([c.text for c in batch])
        if len(vectors) != len(batch):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors")
        for data, vector in zip(batch, vectors):
            db.add(
                Chunk(
                    document_id=document_id,
                    chunk_index=data.index,
                    text=data.text,
                    page_number=data.page_number,
                    section=data.section,
                    token_count=data.token_count,
                    embedding=vector,
                )
            )
        db.flush()
        total += len(batch)
    return total
