from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.exceptions import NotFoundError
from app.db.database import get_db
from app.db.models import EvalRun
from app.evaluation.dataset import available_datasets, load_dataset
from app.evaluation.runner import missing_documents
from app.services import evaluation_service as svc

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"], dependencies=[Depends(require_admin)])


class RunRequest(BaseModel):
    dataset: str = "sample"
    with_generation: bool = True
    judge: bool = False
    # Optional, for experiments: retrieval settings replaced for this run only (recorded and shown on the results).
    retrieval_overrides: dict[str, Any] | None = None


def _summary(r: EvalRun) -> dict:
    return {"id": str(r.id), "status": r.status, "dataset": r.dataset_name, "created_at": r.created_at, "finished_at": r.finished_at,
            "error": r.error, "config": r.config, "metrics": r.metrics or None,
            "cancel_requested": r.cancel_requested}


@router.get("/datasets")
def datasets(db: Session = Depends(get_db)):
    out = []
    for name, path in available_datasets().items():
        ds = load_dataset(path)
        out.append({"name": name, "description": ds.description, "cases": len(ds.cases), "documents": ds.documents,
                    "missing_documents": missing_documents(db, ds)})
    return out


@router.post("/datasets/{name}/seed")
def seed(name: str, db: Session = Depends(get_db)):
    """Adds the dataset's SAMPLE documents to the knowledge base (explicit admin action)."""
    return {"added": svc.seed_dataset_documents(db, svc.get_dataset(name))}


@router.get("/runs")
def runs(db: Session = Depends(get_db)):
    return [_summary(r) for r in svc.list_runs(db)]


@router.post("/runs", status_code=202)
def start(body: RunRequest, background: BackgroundTasks, db: Session = Depends(get_db)):
    run = svc.start_run(db, body.dataset.removesuffix("_dataset"), body.with_generation, body.judge, body.retrieval_overrides)
    background.add_task(svc.execute_run_background, run.id)
    return _summary(run)


@router.post("/runs/{run_id}/continue", status_code=202)
def continue_run(run_id: uuid.UUID, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Finish an incomplete run (for example after a daily API quota ran out): only unfinished questions are run."""
    run = svc.continue_run(db, run_id)
    background.add_task(svc.execute_run_background, run.id)
    return _summary(run)


@router.post("/runs/{run_id}/cancel", status_code=202)
def cancel(run_id: uuid.UUID, db: Session = Depends(get_db)):
    return _summary(svc.cancel_run(db, run_id))


@router.get("/runs/{run_id}")
def run_detail(run_id: uuid.UUID, db: Session = Depends(get_db)):
    run = db.get(EvalRun, run_id)
    if run is None:
        raise NotFoundError("Evaluation run not found.")
    return {**_summary(run), "results": run.results}
