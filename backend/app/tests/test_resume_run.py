"""A run cut short by a daily API quota can be finished later; finished questions are not run (or paid for) twice."""

import json

import pytest
from sqlalchemy import text

from app.core.exceptions import ConflictError, RateLimitError
from app.db.database import get_sessionmaker
from app.db.models import EvalRun
from app.evaluation.dataset import EvalDataset
from app.evaluation.runner import run_evaluation
from app.providers.llm import MockLLM, set_llm
from app.services import evaluation_service as svc
from app.tests.helpers import add_document, classification

CASES = [{"id": f"q{i}", "question": "How long is the tent limited warranty against manufacturing defects?",
          "expected_behavior": "answer", "expected_facts": [["2-year"]], "expected_documents": ["policy.md"]} for i in range(1, 4)]
DATASET = EvalDataset.model_validate({"name": "resume", "documents": ["policy.md"], "cases": CASES})
GOOD = {"can_answer": True, "claims": [{"text": "Tents carry a 2-year limited warranty against manufacturing defects.", "sources": [1], "basis": "stated"}]}


def llm(quota_after: int | None = None) -> tuple[MockLLM, dict]:
    """Answers correctly; after `quota_after` answers it raises the daily-quota error."""
    calls = {"answers": 0}

    def handler(messages, json_mode):
        system = messages[0].content
        if "routing component" in system:
            return json.dumps(classification("question", "tent limited warranty against manufacturing defects"))
        if "customer support assistant" in system:
            if quota_after is not None and calls["answers"] >= quota_after:
                raise RateLimitError("Groq daily quota reached (429).", daily_limit=True)
            calls["answers"] += 1
            return json.dumps(GOOD)
        raise AssertionError("unexpected prompt")

    return MockLLM(handler=handler), calls


def test_runner_skips_kept_rows(db):
    add_document(db)
    mock, calls = llm()
    set_llm(mock)
    first = run_evaluation(db, DATASET)["results"]
    assert calls["answers"] == 3
    mock2, calls2 = llm()
    set_llm(mock2)
    kept = {r["id"]: r for r in first if r["id"] != "q3"}
    again = run_evaluation(db, DATASET, keep=kept)
    assert calls2["answers"] == 1  # only q3 was run
    assert [r["id"] for r in again["results"]] == ["q1", "q2", "q3"]
    assert again["results"][0] is kept["q1"] and again["metrics"]["cases"]["total"] == 3


def test_cancellation_between_questions_preserves_completed_results(db):
    add_document(db)
    mock, calls = llm()
    set_llm(mock)
    cancel = {"requested": False}

    def on_progress(done, _total, _results):
        if done == 1:
            cancel["requested"] = True

    report = run_evaluation(
        db,
        DATASET,
        on_progress=on_progress,
        is_cancelled=lambda: cancel["requested"],
    )

    assert calls["answers"] == 1
    assert [r["id"] for r in report["results"]] == ["q1"]
    assert report["cancelled"] is True
    assert report["metrics"]["partial"] is True
    assert report["metrics"]["completed_cases"] == 1
    assert report["metrics"]["total_cases"] == 3


def test_a_quota_stopped_run_is_finished_by_continuing(db, monkeypatch):
    monkeypatch.setattr(svc, "get_dataset", lambda name: DATASET)
    add_document(db)

    mock, calls = llm(quota_after=1)  # the quota runs out after the first answer
    set_llm(mock)
    run = svc.start_run(db, "resume", True, False)
    svc.execute_run_background(run.id)
    db.expire_all()
    run = db.get(EvalRun, run.id)
    assert run.status == "completed" and "quota" in run.error
    assert [bool(r.get("error")) for r in run.results] == [False, True, True]  # q1 done; q2, q3 "Not run"
    assert calls["answers"] == 1

    # the next day: quota is back
    mock2, calls2 = llm()
    set_llm(mock2)
    svc.continue_run(db, run.id)
    db.expire_all()
    assert db.get(EvalRun, run.id).status == "running" and db.get(EvalRun, run.id).error is None
    svc.execute_run_background(run.id)
    db.expire_all()
    run = db.get(EvalRun, run.id)
    assert calls2["answers"] == 2  # q1 was NOT paid for again
    assert run.status == "completed" and run.error is None
    assert [r["id"] for r in run.results] == ["q1", "q2", "q3"] and not any(r.get("error") for r in run.results)
    assert run.metrics["cases"]["total"] == 3 and run.metrics["end_to_end"]["errors"] == 0
    assert run.config["resumed"] == 1 and "continuing" not in run.config


def test_cancelled_run_can_be_continued(db):
    run = EvalRun(
        status="cancelled",
        dataset_name="resume",
        config={"progress": {"done": 1, "total": 3}},
        results=[{"id": "q1", "passed": True}],
        error="Evaluation cancelled by user",
        cancel_requested=True,
    )
    db.add(run)
    db.commit()

    svc.continue_run(db, run.id)

    db.expire_all()
    resumed = db.get(EvalRun, run.id)
    assert resumed.status == "running"
    assert resumed.error is None
    assert resumed.cancel_requested is False
    assert resumed.config["continuing"] is True


def test_cancelled_run_is_persisted_by_background_execution(db, monkeypatch):
    monkeypatch.setattr(svc, "get_dataset", lambda name: DATASET)
    add_document(db)
    mock, _calls = llm()
    set_llm(mock)
    run = svc.start_run(db, "resume", True, False)
    svc.cancel_run(db, run.id)

    svc.execute_run_background(run.id)

    db.expire_all()
    run = db.get(EvalRun, run.id)
    assert run.status == "cancelled"
    assert run.error == "Evaluation cancelled by user"
    assert run.cancel_requested is False
    assert run.metrics["partial"] is True
    assert run.metrics["completed_cases"] == 0
    assert run.metrics["total_cases"] == 3


def test_interrupted_running_run_is_recovered_only_when_no_active_lock(db, monkeypatch):
    monkeypatch.setattr(svc, "get_dataset", lambda name: DATASET)
    row = {
        "id": "q1",
        "expected_behavior": "answer",
        "retrieved_any": True,
        "recall_at_k": 1.0,
        "precision_at_k": 1.0,
        "reciprocal_rank": 1.0,
    }
    run = EvalRun(
        status="running",
        dataset_name="resume",
        config={
            "with_generation": False,
            "judge": False,
            "progress": {"done": 1, "total": 3},
        },
        results=[row],
    )
    db.add(run)
    db.commit()

    active_db = get_sessionmaker()()
    active_db.execute(
        text("SELECT pg_advisory_lock(hashtextextended(:run_id, 0))"),
        {"run_id": str(run.id)},
    ).scalar()
    assert svc.recover_interrupted_evaluations(db) == 0
    db.expire_all()
    assert db.get(EvalRun, run.id).status == "running"

    active_db.execute(
        text("SELECT pg_advisory_unlock(hashtextextended(:run_id, 0))"),
        {"run_id": str(run.id)},
    )
    active_db.close()

    assert svc.recover_interrupted_evaluations(db) == 1
    db.expire_all()
    recovered = db.get(EvalRun, run.id)
    assert recovered.status == "completed"
    assert recovered.error == "Interrupted by backend restart"
    assert recovered.results == [row]
    assert recovered.metrics["partial"] is True
    assert recovered.metrics["completed_cases"] == 1
    assert recovered.metrics["total_cases"] == 3
    assert recovered.config["progress"] == {"done": 1, "total": 3}


def test_continue_refuses_when_there_is_nothing_to_do_or_it_is_running(db):
    done = EvalRun(status="completed", dataset_name="resume", config={}, results=[{"id": "q1", "passed": True}])
    busy = EvalRun(status="running", dataset_name="resume", config={}, results=[])
    db.add_all([done, busy])
    db.commit()
    with pytest.raises(ConflictError, match="Nothing to continue"):
        svc.continue_run(db, done.id)
    with pytest.raises(ConflictError, match="in progress"):
        svc.continue_run(db, busy.id)


def test_continue_endpoint(client, admin_headers, db):
    run = EvalRun(status="completed", dataset_name="nope", config={}, results=[{"id": "q1", "error": "Not run: quota"}], error="quota")
    db.add(run)
    db.commit()
    assert client.post(f"/api/evaluation/runs/{run.id}/continue").status_code == 401
    r = client.post(f"/api/evaluation/runs/{run.id}/continue", headers=admin_headers)
    assert r.status_code == 202 and r.json()["status"] == "running"
    assert client.post(f"/api/evaluation/runs/{run.id}/continue", headers=admin_headers).status_code == 409  # already running
    assert client.post("/api/evaluation/runs/00000000-0000-0000-0000-000000000000/continue", headers=admin_headers).status_code == 404


def test_cancel_endpoint(client, admin_headers, db):
    run = EvalRun(status="running", dataset_name="resume", config={}, results=[], cancel_requested=False)
    db.add(run)
    db.commit()

    assert client.post(f"/api/evaluation/runs/{run.id}/cancel").status_code == 401
    response = client.post(f"/api/evaluation/runs/{run.id}/cancel", headers=admin_headers)
    assert response.status_code == 202
    assert response.json()["cancel_requested"] is True
    db.expire_all()
    assert db.get(EvalRun, run.id).cancel_requested is True

    assert client.post(f"/api/evaluation/runs/{run.id}/cancel", headers=admin_headers).status_code == 202
    run.status = "completed"
    db.commit()
    assert client.post(f"/api/evaluation/runs/{run.id}/cancel", headers=admin_headers).status_code == 409
