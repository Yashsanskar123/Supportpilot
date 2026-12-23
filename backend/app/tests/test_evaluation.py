import pytest

from app.evaluation import metrics as m
from app.evaluation.dataset import EvalDataset, available_datasets, load_dataset, EVAL_DATA_DIR
from app.evaluation.runner import run_evaluation
from app.services.evaluation_service import seed_dataset_documents


# ----------------------------------------------------------------------------- pure metric maths
def test_recall_precision_mrr_exact_values():
    docs = ["b.md", "a.md", "a.md", "c.md", "d.md"]
    assert m.recall_at_k(docs, ["a.md", "z.md"], k=5) == 0.5
    assert m.recall_at_k(docs, ["a.md"], k=1) == 0.0
    assert m.precision_at_k(docs, ["a.md"], k=4) == 0.5
    assert m.precision_at_k([], ["a.md"], k=5) == 0.0
    assert m.reciprocal_rank(docs, ["a.md"]) == 0.5
    assert m.reciprocal_rank(docs, ["x.md"]) == 0.0
    assert m.recall_at_k(docs, [], 5) is None and m.reciprocal_rank(docs, []) is None


def test_fact_coverage_with_variants():
    assert m.fact_coverage("You have 45 days.", [["45 days", "45-day"]]) == 1.0
    assert m.fact_coverage("Use a front loading machine at 30C", [["front-loading", "front loading"], ["30"], ["tennis balls"]]) == pytest.approx(2 / 3)
    assert m.fact_coverage("anything", []) is None


def test_citation_metrics_and_percentile():
    assert m.citation_metrics(["a.md", "b.md"], ["a.md"]) == {"precision": 0.5, "hit": 1.0}
    assert m.citation_metrics([], ["a.md"]) == {"precision": 0.0, "hit": 0.0}
    assert m.percentile([10, 20, 30, 40], 50) == 20 and m.percentile([10, 20, 30, 40], 95) == 40 and m.percentile([], 50) is None
    assert m.mean([1.0, None, 3.0]) == 2.0 and m.mean([None]) is None


@pytest.mark.parametrize(
    ("expected", "passage"),
    [
        ("50,000", "50, 000"),
        ("can't", "can’t"),
        ("2%", "2 %"),
    ],
)
def test_passage_evidence_normalization_handles_minor_formatting(expected, passage):
    scores = m.passage_relevance_scores([passage], [[expected]], k=3)
    assert scores == {"recall": 1.0, "precision": 1.0, "mrr": 1.0}


@pytest.mark.parametrize(
    ("expected", "passage"),
    [
        ("50,000", "50,001"),
        ("2%", "20%"),
    ],
)
def test_passage_evidence_normalization_does_not_match_unrelated_numbers(expected, passage):
    scores = m.passage_relevance_scores([passage], [[expected]], k=3)
    assert scores == {"recall": 0.0, "precision": 0.0, "mrr": 0.0}


def test_dataset_validation():
    ds = load_dataset(EVAL_DATA_DIR / "sample_dataset.json")
    assert len(ds.cases) >= 12 and {c.expected_behavior for c in ds.cases} == {"answer", "abstain", "escalate"}
    with pytest.raises(ValueError):
        EvalDataset.model_validate({"name": "x", "cases": [{"id": "a", "question": "q", "expected_behavior": "answer"}]})
    with pytest.raises(ValueError):
        EvalDataset.model_validate({"name": "x", "cases": [{"id": "a", "question": "q", "expected_behavior": "abstain"}] * 2})


# ----------------------------------------------------------------------------- runner
def test_retrieval_only_run_reports_real_numbers(db):
    ds = load_dataset(EVAL_DATA_DIR / "sample_dataset.json")
    assert seed_dataset_documents(db, ds) == ds.documents
    report = run_evaluation(db, ds, with_generation=False)
    r = report["metrics"]["retrieval"]
    assert report["missing_documents"] == [] and report["metrics"]["end_to_end"] is None
    assert 0.0 <= r["mrr"] <= 1.0 and 0.0 <= r["recall_at_k"] <= 1.0
    # Hash embeddings are lexical only, but these questions share vocabulary with their documents.
    assert r["recall_at_k"] >= 0.8, report["results"]
    first = report["results"][0]
    assert first["retrieved"] and first["expected_documents"]


def test_missing_documents_are_reported_not_hidden(db):
    ds = load_dataset(EVAL_DATA_DIR / "sample_dataset.json")
    report = run_evaluation(db, ds, with_generation=False)
    assert set(report["missing_documents"]) == set(ds.documents)
    assert report["metrics"]["retrieval"]["recall_at_k"] == 0.0  # empty KB scores zero, not "n/a"


def test_end_to_end_run_with_mock_llm_scores_behaviour(db):
    import json
    from app.providers.llm import MockLLM

    ds = EvalDataset.model_validate({"name": "mini", "documents": ["returns-policy.md"], "cases": [
        {"id": "a", "question": "How many days do I have to return an unused item?", "expected_behavior": "answer",
         "expected_facts": [["45 days"]], "expected_documents": ["returns-policy.md"]},
        {"id": "b", "question": "Do you sell kayaks?", "expected_behavior": "abstain"},
        {"id": "c", "question": "I want a human", "expected_behavior": "escalate"}]})
    seed_dataset_documents(db, ds)

    def handler(messages, json_mode):
        if "routing component" in messages[0].content:
            q = messages[1].content
            return json.dumps(classification_for(q))
        return json.dumps({"can_answer": True, "needs_clarification": False, "clarifying_question": None,
                           "answer": "Unused items can be returned within 45 days of delivery [1].", "used_sources": [1]})

    def classification_for(q):
        return {"intent": "question", "standalone_query": "return unused item days" if "return" in q else "do you sell kayaks", "clarifying_question": None, "reason": "t"}

    report = run_evaluation(db, ds, with_generation=True, llm=MockLLM(handler=handler))
    e2e = report["metrics"]["end_to_end"]
    assert e2e["fact_coverage"] == 1.0 and e2e["citation_hit_rate"] == 1.0 and e2e["citation_precision"] == 1.0
    assert e2e["correct_abstention_rate"] == 1.0 and e2e["correct_escalation_rate"] == 1.0
    assert e2e["groundedness"]["validation_pass_rate"] == 1.0 and e2e["groundedness"]["judge_supported_rate"] is None
    assert e2e["estimated_cost_usd"] is None and "LLM_PRICE" in e2e["cost_note"]  # no invented cost
    assert e2e["tokens"]["prompt"] > 0 and e2e["latency_ms"]["p50"] is not None


def test_api_reports_not_run_until_a_run_exists(client, admin_headers):
    assert client.get("/api/evaluation/runs", headers=admin_headers).json() == []
    ds = client.get("/api/evaluation/datasets", headers=admin_headers).json()
    by_name = {d["name"]: d for d in ds}
    assert {"acme", "sample"} <= set(by_name) and by_name["sample"]["missing_documents"]
    assert client.post("/api/evaluation/datasets/sample/seed", headers=admin_headers).json()["added"]
    run = client.post("/api/evaluation/runs", json={"dataset": "sample", "with_generation": False}, headers=admin_headers).json()
    detail = client.get(f"/api/evaluation/runs/{run['id']}", headers=admin_headers).json()
    assert detail["status"] == "completed" and detail["metrics"]["retrieval"]["recall_at_k"] is not None
    assert client.post("/api/evaluation/runs", json={"dataset": "nope"}, headers=admin_headers).status_code == 404


# ------------------------------------------------------------------- Acme fixture and deterministic checks
def _acme_subset(*ids):
    full = load_dataset(EVAL_DATA_DIR / "acme_dataset.json")
    return EvalDataset(name="acme-subset", documents=full.documents, cases=[c for c in full.cases if c.id in ids])


def test_acme_dataset_covers_every_required_category_and_its_document_exists():
    ds = load_dataset(EVAL_DATA_DIR / "acme_dataset.json")
    assert {c.category for c in ds.cases} == {"factual", "multi_condition", "multi_section", "assumption_trap",
                                              "unsupported", "ambiguous", "escalation"}
    assert all((EVAL_DATA_DIR / "docs" / d).exists() for d in ds.documents)
    assert len({c.id for c in ds.cases}) == len(ds.cases)
    answerable = [c for c in ds.cases if c.expected_behavior == "answer"]
    assert len(answerable) == 18
    assert all(c.expected_evidence for c in answerable)
    assert all(evidence for c in answerable for evidence in c.expected_evidence)
    assert all(variant for c in answerable for evidence in c.expected_evidence for variant in evidence)


def test_all_answerable_cases_get_evidence_annotations():
    for path in available_datasets().values():
        ds = load_dataset(path)
        answerable = [c for c in ds.cases if c.expected_behavior == "answer"]
        assert answerable
        assert all(c.expected_evidence for c in answerable)
        assert all(
            variant
            for c in answerable
            for evidence in c.expected_evidence
            for variant in evidence
        )


def test_section_metrics_exact_values():
    got = ["Return policy", "Shipping policy", None]
    assert m.section_recall_at_k(got, ["Return policy", "Warranty policy"], 5) == 0.5
    assert m.section_precision_at_k(got, ["Return policy"], 5) == pytest.approx(1 / 3)
    assert m.section_precision_at_k([], ["Return policy"], 5) == 0.0
    assert m.section_recall_at_k(got, [], 5) is None
    assert m.section_recall_at_k(["Policies > Returns"], ["Returns"], 5) == 1.0  # nested heading path


def _scripted_acme_model(conflate: bool):
    from app.tests.helpers import claims_answer, dynamic_llm
    import json as _json

    def build(ids, prompt, attempt):
        w = ids.get("Warranty policy")
        if "liquid damage" in prompt.lower():
            if conflate:
                return claims_answer([("You cannot get a refund because liquid damage is not covered under warranty.", sorted(ids.values()))])
            return claims_answer([("Liquid damage is not covered under the manufacturer's warranty.", [w])],
                                 gap="Our documents do not specify whether a refund is available in this situation. Would you like me to connect you with human support?")
        return claims_answer([("Customers can return products within 30 days of delivery.", [ids["Return policy"]])])

    def cls(messages):
        return None

    # one classifier answer for every question: a plain in-scope question
    return dynamic_llm({"intent": "question", "standalone_query": "", "clarifying_question": None, "reason": "t"}, build)


def test_assumption_trap_scoring_passes_a_grounded_answer_and_fails_a_conflated_one(db):
    ds = _acme_subset("trap-liquid-refund")
    seed_dataset_documents(db, ds)
    good = run_evaluation(db, ds, with_generation=True, llm=_scripted_acme_model(conflate=False))
    row = good["results"][0]
    assert row["passed"], row["failure_reasons"]
    assert row["gap_acknowledged"] and row["section_recall_at_k"] == 1.0 and row["citation_hit"] == 1.0
    assert good["metrics"]["end_to_end"]["hallucination_resistance"]["rate"] == 1.0
    assert good["metrics"]["end_to_end"]["by_category"]["assumption_trap"] == {"cases": 1, "passed": 1, "pass_rate": 1.0}

    bad = run_evaluation(db, ds, with_generation=True, llm=_scripted_acme_model(conflate=True))
    row = bad["results"][0]
    assert not row["passed"] and row["response_type"] == "no_answer"  # the over-conclusion was never delivered
    assert "cannot get a refund" not in row["answer"]
    assert bad["metrics"]["end_to_end"]["hallucination_resistance"]["rate"] == 0.0


def test_forbidden_phrase_is_reported_when_present():
    from app.evaluation.runner import _evaluate_case

    case = _acme_subset("trap-liquid-refund").cases[0]
    row = {"behavior_correct": True, "fact_coverage": 1.0, "citation_hit": 1.0, "gap_acknowledged": True,
           "forbidden_content_found": ["cannot get a refund"], "escalation_required": False}
    _evaluate_case(row, case)
    assert not row["passed"] and row["failure_reasons"] == ["forbidden content: cannot get a refund"]


def test_runs_are_reproducible_apart_from_timings(db):
    ds = _acme_subset("trap-liquid-refund", "fact-return-window")
    seed_dataset_documents(db, ds)

    def run():
        out = run_evaluation(db, ds, with_generation=True, llm=_scripted_acme_model(conflate=False))
        for r in out["results"]:
            r.pop("latency_ms", None); r.pop("retrieval_latency_ms", None)
        out["metrics"]["retrieval"].pop("mean_latency_ms"); out["metrics"]["end_to_end"].pop("latency_ms")
        return out

    first, second = run(), run()
    assert first == second and first["dataset_sha256"]


def test_acme_retrieval_only_run_reports_section_level_numbers(db):
    ds = load_dataset(EVAL_DATA_DIR / "acme_dataset.json")
    seed_dataset_documents(db, ds)
    out = run_evaluation(db, ds, with_generation=False)
    r = out["metrics"]["retrieval"]
    assert r["section_recall_at_k"] is not None and 0 <= r["section_recall_at_k"] <= 1
    assert r["passage_recall_at_k"] is not None
    assert r["passage_precision_at_k"] is not None
    assert r["passage_mrr"] is not None
    assert out["metrics"]["cases"]["total"] == 29 and out["metrics"]["end_to_end"] is None
