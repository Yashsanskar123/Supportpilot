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


def unfinished(results: list[dict]) -> list[dict]:
    """Rows without a scored answer: not run (quota stopped the run) or failed on a provider error."""
    return [r for r in (results or []) if r.get("error")]


def continue_run(db: Session, run_id: uuid.UUID) -> EvalRun:
    """Re-queue an incomplete run so that only its unfinished questions are run. Finished rows are kept as they are."""
    run = db.get(EvalRun, run_id)
    if run is None:
        raise NotFoundError("Evaluation run not found.")
    if run.status == "running":
        raise ConflictError("This run is still in progress.")
    if run.status != "completed" or not unfinished(run.results):
        raise ConflictError("Nothing to continue: every question in this run already has a result.")
    run.status, run.error, run.finished_at = "running", None, None
    run.config = {**(run.config or {}), "continuing": True, "resumed": int((run.config or {}).get("resumed", 0)) + 1}
    db.commit()
    return run


def execute_run_background(run_id: uuid.UUID) -> None:
    with get_sessionmaker()() as db:
        run = db.get(EvalRun, run_id)
        if run is None:
            return
        base_config = dict(run.config or {})
        keep = {r["id"]: r for r in (run.results or []) if not r.get("error")} if base_config.get("continuing") else None

        earlier = {r["id"]: r for r in (run.results or [])} if keep is not None else {}

        def save_progress(done: int, total: int, results: list) -> None:
            # Partial results are persisted after every question, so a crash or a spent quota never loses the work.
            # While continuing, rows not reached yet stay as they were rather than disappearing.
            seen = {r["id"] for r in results}
            run.config = {**base_config, "progress": {"done": done, "total": total}}
            run.results = list(results) + [r for rid, r in earlier.items() if rid not in seen]
            db.commit()

        def note_wait(seconds: float, reason: str) -> None:
            progress = dict((run.config or {}).get("progress") or {})
            run.config = {**base_config, "progress": {**progress, "waiting_s": round(seconds), "waiting_reason": reason}}
            db.commit()

        try:
            report = run_evaluation(db, get_dataset(run.dataset_name),
                                    with_generation=base_config.get("with_generation", True), use_judge=base_config.get("judge", False),
                                    on_progress=save_progress, on_wait=note_wait, keep=keep)
            run.config = report["config"] | {"missing_documents": report["missing_documents"],
                                             "rate_limit_retries": report["rate_limit_retries"],
                                             "resumed": base_config.get("resumed", 0)}
            run.metrics, run.results = report["metrics"], report["results"]
            run.error = report["incomplete_reason"]  # set => completed, but some questions were not run
            run.status = "completed"
        except Exception as exc:  # recorded, not swallowed: the UI shows the error
            logger.exception("Evaluation run failed")
            db.rollback()
            run.status, run.error = "failed", getattr(exc, "message", None) or f"{exc.__class__.__name__}"
        run.finished_at = datetime.now(timezone.utc)
        db.commit()


def list_runs(db: Session, limit: int = 20) -> list[EvalRun]:
    return list(db.scalars(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit)))
