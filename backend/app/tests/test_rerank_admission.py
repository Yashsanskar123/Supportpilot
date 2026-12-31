"""The cross-encoder must see candidates BEFORE the cosine/keyword gate throws them away.

Real failure: question "What is the daily limit for room rent?" vs a clause worded "Room, Board & Nursing Expenses ...
Up to 1% of the Sum Insured per day". The clause shares one query word and its cosine is low, so the gate dropped it and the
cross-encoder (which would have scored it highly) never saw it. A fake cross-encoder stands in for the model here,
so these tests check the pipeline logic, not the model."""

import pytest

from app.providers.embeddings import HashEmbedder
from app.rag import hybrid_search
from app.rag.hybrid_search import HybridRetriever
from app.rag.types import RetrievalConfig
from app.tests.helpers import add_document

POLICY = b"""Benefits

Room, Board & Nursing Expenses and Service Charges: up to 1 percent of the Sum Insured per day.

Intensive care unit charges: up to 2 percent of the Sum Insured per day.

Ambulance charges: 1 percent of the Sum Insured, maximum INR 1500.

Add-on covers

Removal of Room & ICU rent sub-limits: available as an optional add-on cover.

Contact

Our branch offices are open on weekdays from nine to six.
"""
QUESTION = "What is the daily limit for room rent?"
CLAUSE, ADDON, CONTACT = "Room, Board & Nursing", "Removal of Room & ICU rent", "branch offices"


def fake_cross_encoder(scores_by_phrase: dict[str, float], default: float = -8.0):
    """Stands in for the model: scores a passage by a phrase it contains, like a real model would by meaning."""
    calls = []

    def fake(query, chunks, method, model):
        calls.append([c.text[:25] for c in chunks])
        for c in chunks:
            c.rerank_score = next((v for k, v in scores_by_phrase.items() if k in c.text), default)
        return sorted(chunks, key=lambda c: -(c.rerank_score or 0))

    fake.calls = calls
    return fake


@pytest.fixture()
def retriever(db):
    add_document(db, "policy.txt", POLICY, chunk_size=28)
    return HybridRetriever(db, HashEmbedder(384))


def cfg(**kw) -> RetrievalConfig:
    return RetrievalConfig(similarity_threshold=0.30, final_context_size=3, **kw)


def texts(result):
    return " | ".join(c.text for c in result.chunks)


def test_precondition_the_old_gate_alone_drops_the_clause(retriever):
    """If this stops being true the other tests prove nothing: the clause must fail the cosine/keyword gate."""
    result = retriever.retrieve(QUESTION, cfg())
    assert CLAUSE not in texts(result)


def test_a_confident_cross_encoder_rescues_a_clause_the_gate_dropped(retriever, monkeypatch):
    fake = fake_cross_encoder({CLAUSE: 6.0, ADDON: 1.0, CONTACT: -9.0})
    monkeypatch.setattr(hybrid_search, "rerank", fake)
    result = retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder"))
    assert result.chunks[0].text.startswith("Room, Board") or CLAUSE in result.chunks[0].text  # best score first
    assert result.diagnostics["admitted_by_reranker"] >= 1
    assert CONTACT not in texts(result)  # a confidently irrelevant passage is not admitted


def test_a_candidate_the_gate_passed_is_never_lost(retriever, monkeypatch):
    """Union rule: switching the cross-encoder on cannot remove anything the old pipeline would have returned."""
    before = {c.chunk_id for c in retriever.retrieve(QUESTION, cfg()).chunks}
    monkeypatch.setattr(hybrid_search, "rerank", fake_cross_encoder({}, default=-9.0))  # the model likes nothing
    after = {c.chunk_id for c in retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder")).chunks}
    assert before <= after


def test_unanswerable_questions_still_get_no_context_when_the_model_scores_everything_low(retriever, monkeypatch):
    monkeypatch.setattr(hybrid_search, "rerank", fake_cross_encoder({}, default=-9.0))
    result = retriever.retrieve("What is the capital of Mongolia?", cfg(rerank_enabled=True, reranker="cross_encoder"))
    assert result.chunks == [] and result.diagnostics["reason"] == "no_relevant_chunks"


def test_the_admission_threshold_is_configurable_and_can_be_switched_off(retriever, monkeypatch):
    fake = fake_cross_encoder({CLAUSE: 3.0})
    monkeypatch.setattr(hybrid_search, "rerank", fake)
    strict = retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder", rerank_admit_score=5.0))
    lenient = retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder", rerank_admit_score=1.0))
    off = retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder", rerank_admit_score=None))
    assert CLAUSE not in texts(strict) and CLAUSE in texts(lenient) and CLAUSE not in texts(off)


def test_only_the_configured_pool_is_scored(retriever, monkeypatch):
    fake = fake_cross_encoder({})
    monkeypatch.setattr(hybrid_search, "rerank", fake)
    retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder", rerank_pool=2))
    assert len(fake.calls[0]) <= 2


def test_no_padding_without_a_cross_encoder(retriever):
    """The earlier 'backfill' added weak passages whenever exactly one passed the gate. Nothing pads the context now."""
    result = retriever.retrieve(QUESTION, cfg())
    assert result.diagnostics.get("fallback_used") is None
    assert all(c.vector_similarity >= 0.30 or c.keyword_coverage >= 0.5 for c in result.chunks)


def test_the_explain_trace_shows_every_candidate_and_why(retriever, monkeypatch):
    monkeypatch.setattr(hybrid_search, "rerank", fake_cross_encoder({CLAUSE: 6.0}))
    result = retriever.retrieve(QUESTION, cfg(rerank_enabled=True, reranker="cross_encoder"), trace=True)
    rows = result.diagnostics["trace"]
    clause = next(r for r in rows if CLAUSE in r["text"])
    assert clause["passes_gate"] is False and clause["rerank_score"] == 6.0 and clause["admitted"] and clause["selected"]
    assert all({"vector_rank", "keyword_rank", "rrf", "passes_gate", "rerank_score", "admitted", "selected"} <= r.keys() for r in rows)
    assert "trace" not in retriever.retrieve(QUESTION, cfg()).diagnostics  # off unless asked for


# ----------------------------------------------------------------------------- explain, warm-up, overrides
def test_explain_names_the_reason_a_passage_was_not_selected(retriever, monkeypatch, capsys, db):
    from app import cli
    from app.rag.diagnostics import explain_row, format_trace

    monkeypatch.setattr(hybrid_search, "rerank", fake_cross_encoder({CLAUSE: 1.0}))
    c = cfg(rerank_enabled=True, reranker="cross_encoder", rerank_admit_score=2.0)
    rows = retriever.retrieve(QUESTION, c, trace=True).diagnostics["trace"]
    clause = next(r for r in rows if CLAUSE in r["text"])
    assert "below the admit score 2.0" in explain_row(clause, c)
    out = format_trace(rows, c, expect=["Board & Nursing", "no such phrase"])
    assert '★ "Board & Nursing"' in out and "below the admit score" in out and "no candidate contains it" in out
    assert cli.retrieval_explain("What is the daily limit for room rent?", "policy.txt", ["Nursing"], 10) == 0
    assert "Question:" in capsys.readouterr().out
    assert cli.retrieval_explain("anything", "missing.pdf", [], 5) == 1


def test_warm_up_loads_the_cross_encoder_only_when_the_saved_settings_use_one(db, monkeypatch):
    from app.rag import warmup
    from app.services.settings_service import get_assistant_settings

    loaded = []

    class Model:
        def predict(self, pairs):
            loaded.append(pairs)
            return [0.0]

    monkeypatch.setattr(warmup, "_get_cross_encoder", lambda name: Model())
    assert warmup.warm_up_reranker() is None and loaded == []  # rerank is off by default
    row = get_assistant_settings(db)
    row.retrieval = {"rerank_enabled": True, "reranker": "cross_encoder"}
    db.commit()
    assert warmup.warm_up_reranker() is not None and len(loaded) == 1
    monkeypatch.setattr(warmup, "_get_cross_encoder", lambda name: (_ for _ in ()).throw(RuntimeError("offline")))
    assert warmup.warm_up_reranker() is None  # logged, never raised


def test_evaluation_overrides_are_explicit_validated_and_recorded(db):
    from app.core.exceptions import ValidationFailed
    from app.evaluation.runner import apply_retrieval_overrides
    from app.services import evaluation_service as svc

    base = RetrievalConfig(max_context_tokens=1500, final_context_size=3)
    assert apply_retrieval_overrides(base, None) is base and apply_retrieval_overrides(base, {}) is base
    over = apply_retrieval_overrides(base, {"max_context_tokens": 4000})
    assert over.max_context_tokens == 4000 and over.final_context_size == 3 and base.max_context_tokens == 1500
    with pytest.raises(ValidationFailed, match="Unknown retrieval setting"):
        apply_retrieval_overrides(base, {"max_context_token": 4000})
    with pytest.raises(ValidationFailed, match="max_context_tokens"):
        apply_retrieval_overrides(base, {"max_context_tokens": 5})
    run = svc.start_run(db, "sample", False, False, {"rerank_pool": 10})
    assert run.config["retrieval_overrides"] == {"rerank_pool": 10}
    with pytest.raises(ValidationFailed):
        svc.start_run(db, "sample", False, False, {"nonsense": 1})


def test_an_evaluation_without_overrides_uses_the_saved_settings_not_a_hidden_budget(db):
    """Regression: the runner once forced max_context_tokens=3000, so results described a config live chat never used."""
    from app.evaluation.dataset import EvalDataset
    from app.evaluation.runner import run_evaluation
    from app.services.settings_service import get_assistant_settings

    add_document(db, "policy.txt", POLICY, chunk_size=28)
    row = get_assistant_settings(db)
    row.retrieval = {"max_context_tokens": 777}
    db.commit()
    ds = EvalDataset.model_validate({"name": "d", "documents": ["policy.txt"], "cases": [
        {"id": "q", "question": QUESTION, "expected_behavior": "answer", "expected_facts": [["1 percent"]], "expected_documents": ["policy.txt"]}]})
    report = run_evaluation(db, ds, with_generation=False)
    assert report["config"]["retrieval"]["max_context_tokens"] == 777 and report["config"]["retrieval_overrides"] == {}
    report = run_evaluation(db, ds, with_generation=False, retrieval_overrides={"max_context_tokens": 2000})
    assert report["config"]["retrieval"]["max_context_tokens"] == 2000 and report["config"]["retrieval_overrides"] == {"max_context_tokens": 2000}
