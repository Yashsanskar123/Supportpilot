"""Evaluation persistence + sample-document seeding (kept apart from the live chat path)."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.database import get_sessionmaker
from app.db.models import EvalRun
from app.evaluation.dataset import EVAL_DATA_DIR, EvalDataset, available_datasets, load_dataset
from app.evaluation.judge import judge_failed
from app.evaluation.runner import missing_documents, run_evaluation, summarize
from app.services.document_service import create_document
from app.services.ingestion_service import ingest_document
from app.core.config import get_settings
from app.core.exceptions import ConflictError, NotFoundError
from app.services.settings_service import get_assistant_settings, get_retrieval_config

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


def start_run(db: Session, dataset_name: str, with_generation: bool, use_judge: bool, retrieval_overrides: dict | None = None) -> EvalRun:
    get_dataset(dataset_name)  # validates the name
    if retrieval_overrides:
        from app.rag.types import RetrievalConfig
        from app.core.exceptions import ValidationFailed

        unknown = sorted(set(retrieval_overrides) - set(RetrievalConfig.model_fields))
        if unknown:  # refuse now, not minutes later inside the background task
            raise ValidationFailed(f"Unknown retrieval setting(s): {', '.join(unknown)}.")
    run = EvalRun(status="running", dataset_name=dataset_name,
                  config={"with_generation": with_generation, "judge": use_judge, "retrieval_overrides": retrieval_overrides or {}})
    db.add(run)
    db.commit()
    return run


def unfinished(results: list[dict]) -> list[dict]:
    """Rows that still need work: not run (quota stopped the run), failed on a provider error, or answered fine but
    whose groundedness judge failed (only the judge is run again for those)."""
    return [r for r in (results or []) if r.get("error") or judge_failed(r)]


def continue_run(db: Session, run_id: uuid.UUID) -> EvalRun:
    """Re-queue an incomplete run so that only its unfinished questions are run. Finished rows are kept as they are."""
    run = db.get(EvalRun, run_id)
    if run is None:
        raise NotFoundError("Evaluation run not found.")
    if run.status == "running":
        raise ConflictError("This run is still in progress.")
    progress = dict((run.config or {}).get("progress") or {})
    incomplete_progress = (
        isinstance(progress.get("done"), int)
        and isinstance(progress.get("total"), int)
        and progress["done"] < progress["total"]
    )
    if run.status == "cancelled":
        if not incomplete_progress:
            raise ConflictError("Nothing to continue: every question in this run already has a result.")
    elif run.status != "completed" or not (unfinished(run.results) or incomplete_progress):
        raise ConflictError("Nothing to continue: every question in this run already has a result.")
    run.status, run.error, run.finished_at, run.cancel_requested = "running", None, None, False
    run.config = {**(run.config or {}), "continuing": True, "resumed": int((run.config or {}).get("resumed", 0)) + 1}
    db.commit()
    return run


def cancel_run(db: Session, run_id: uuid.UUID) -> EvalRun:
    run = db.get(EvalRun, run_id)
    if run is None:
        raise NotFoundError("Evaluation run not found.")
    if run.status != "running":
        raise ConflictError("Only a running evaluation can be cancelled.")
    run.cancel_requested = True
    db.commit()
    return run


class _RunLock:
    """A session-level PostgreSQL advisory lock held on its OWN connection.

    Session-level advisory locks belong to a database connection, not to a SQLAlchemy Session. A Session may hand
    its connection back to the pool at every commit and take a different one for the next statement, so taking the
    lock through the Session and releasing it later could address two different connections: the unlock does
    nothing, the lock stays on a pooled connection, and the next Continue of the same run waits on it forever. A
    dedicated autocommit connection is taken once, used for both calls, and closed (or discarded if the unlock
    cannot be confirmed) at the end.
    """

    def __init__(self, db: Session, run_id: uuid.UUID, *, try_only: bool = False):
        self._key = {"run_id": str(run_id)}
        self._conn = db.get_bind().connect().execution_options(isolation_level="AUTOCOMMIT")
        operation = "pg_try_advisory_lock" if try_only else "pg_advisory_lock"
        try:
            got = self._conn.execute(text(f"SELECT {operation}(hashtextextended(:run_id, 0))"), self._key).scalar()
            # pg_try_advisory_lock returns true/false; the blocking pg_advisory_lock returns void (None) once it has the lock.
            self.acquired = bool(got) if try_only else True
        except BaseException:
            self._conn.invalidate()
            self._conn.close()
            raise
        if not self.acquired:
            self._conn.close()

    def release(self) -> None:
        if not self.acquired:
            return
        self.acquired = False
        try:
            released = self._conn.execute(text("SELECT pg_advisory_unlock(hashtextextended(:run_id, 0))"), self._key).scalar()
        except Exception:
            released = False
        if not released:
            self._conn.invalidate()  # never return a connection that may still hold the lock to the pool
        self._conn.close()


def recover_interrupted_evaluations(db: Session) -> int:
    """Recover running rows only when no process currently holds their advisory lock."""
    running = list(db.scalars(select(EvalRun).where(EvalRun.status == "running")))
    recovered = 0
    settings = get_settings()
    for run in running:
        lock = _RunLock(db, run.id, try_only=True)
        if not lock.acquired:
            continue
        try:
            dataset = get_dataset(run.dataset_name)
            cfg = get_retrieval_config(get_assistant_settings(db))
            completed = [r for r in (run.results or []) if not r.get("error")]
            with_generation = (run.config or {}).get("with_generation", True)
            use_judge = (run.config or {}).get("judge", False)
            metrics = summarize(
                completed,
                dataset,
                cfg.final_context_size,
                with_generation,
                use_judge,
                (settings.llm_price_input_per_1m, settings.llm_price_output_per_1m),
            )
            metrics.update(
                partial=True,
                cancelled=False,
                completed_cases=len(completed),
                total_cases=len(dataset.cases),
            )
            run.status = "completed"
            run.error = "Interrupted by backend restart"
            run.results = completed
            run.metrics = metrics
            run.config = {
                **(run.config or {}),
                "partial": True,
                "interrupted": True,
                "progress": {"done": len(completed), "total": len(dataset.cases)},
            }
            run.cancel_requested = False
            run.finished_at = datetime.now(timezone.utc)
            db.commit()
            recovered += 1
        finally:
            lock.release()
    return recovered


def execute_run_background(run_id: uuid.UUID) -> None:
    with get_sessionmaker()() as db:
        lock = _RunLock(db, run_id)
        try:
            run = db.get(EvalRun, run_id)
            if run is None:
                return
            base_config = dict(run.config or {})
            keep = {r["id"]: r for r in (run.results or []) if not r.get("error")} if base_config.get("continuing") else None

            earlier = {r["id"]: r for r in (run.results or [])} if keep is not None else {}

            def is_cancelled() -> bool:
                db.refresh(run, ["cancel_requested"])
                return run.cancel_requested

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
                                        on_progress=save_progress, on_wait=note_wait, keep=keep,
                                        retrieval_overrides=base_config.get("retrieval_overrides") or None,
                                        is_cancelled=is_cancelled)
                run.config = report["config"] | {
                    "missing_documents": report["missing_documents"],
                    "rate_limit_retries": report["rate_limit_retries"],
                    "resumed": base_config.get("resumed", 0),
                    "partial": report["metrics"]["partial"],
                    "progress": {
                        "done": report["metrics"]["completed_cases"],
                        "total": report["metrics"]["total_cases"],
                    },
                }
                run.metrics, run.results = report["metrics"], report["results"]
                run.error = report["incomplete_reason"]
                run.status = "cancelled" if report["cancelled"] else "completed"
                run.cancel_requested = False
            except Exception as exc:  # recorded, not swallowed: the UI shows the error
                logger.exception("Evaluation run failed")
                db.rollback()
                run.status, run.error = "failed", getattr(exc, "message", None) or f"{exc.__class__.__name__}"
                run.cancel_requested = False
            run.finished_at = datetime.now(timezone.utc)
            db.commit()
        finally:
            lock.release()


def list_runs(db: Session, limit: int = 20) -> list[EvalRun]:
    return list(db.scalars(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit)))
