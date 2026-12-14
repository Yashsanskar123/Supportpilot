"""Evaluation persistence + sample-document seeding (kept apart from the live chat path)."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.database import get_sessionmaker
from app.db.models import EvalRun
from app.evaluation.dataset import EVAL_DATA_DIR, EvalDataset, available_datasets, load_dataset
from app.evaluation.runner import missing_documents, run_evaluation
from app.services.document_service import create_document
from app.services.ingestion_service import ingest_document
from app.core.exceptions import ConflictError, NotFoundError

logger = logging.getLogger(__name__)


def seed_dataset_documents(db: Session, dataset: EvalDataset) -> list[str]:
    """Uploads+indexes the dataset's sample documents that are not already indexed."""
    added = []
    for name in missing_documents(db, dataset):
        path = EVAL_DATA_DIR / "docs" / name
        if not path.exists():
            raise NotFoundError(f"Sample document '{name}' not found in eval_data/docs.")
        try:
            doc = create_document(db, name, path.read_bytes())
        except ConflictError:
            continue  # same content already uploaded under another name
        ingest_document(db, doc.id)
        added.append(name)
    return added


def get_dataset(name: str) -> EvalDataset:
    datasets = available_datasets()
    if name not in datasets:
        raise NotFoundError(f"Unknown dataset '{name}'.")
    return load_dataset(datasets[name])


def start_run(db: Session, dataset_name: str, with_generation: bool, use_judge: bool) -> EvalRun:
    get_dataset(dataset_name)  # validates the name
    run = EvalRun(status="running", dataset_name=dataset_name, config={"with_generation": with_generation, "judge": use_judge})
    db.add(run)
    db.commit()
    return run


def execute_run_background(run_id: uuid.UUID) -> None:
    with get_sessionmaker()() as db:
        run = db.get(EvalRun, run_id)
        if run is None:
            return
        try:
            report = run_evaluation(db, get_dataset(run.dataset_name),
                                    with_generation=run.config.get("with_generation", True), use_judge=run.config.get("judge", False))
            run.config, run.metrics, run.results = report["config"] | {"missing_documents": report["missing_documents"]}, report["metrics"], report["results"]
            run.status = "completed"
        except Exception as exc:  # recorded, not swallowed: the UI shows the error
            logger.exception("Evaluation run failed")
            run.status, run.error = "failed", getattr(exc, "message", None) or f"{exc.__class__.__name__}"
        run.finished_at = datetime.now(timezone.utc)
        db.commit()


def list_runs(db: Session, limit: int = 20) -> list[EvalRun]:
    return list(db.scalars(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit)))
