"""Evaluation runner. Lives outside the live chat request path and never writes conversations.

Two layers:
  * Retrieval metrics (no LLM needed): Recall@K, Precision@K, MRR over answerable cases, plus how
    often retrieval returns evidence for questions that should NOT be answerable.
  * End-to-end metrics (needs the configured LLM): runs the real agent graph per case, then scores
    fact coverage, groundedness, citation correctness, abstention / escalation behaviour, latency and
    token usage.

Groundedness is reported in two clearly separate forms:
  * ``validation_pass_rate``: share of delivered answers passing the deterministic validator
    (citation + number + wording-support checks). A heuristic.
  * ``judge_supported_rate``: optional LLM-as-judge (``use_judge=True``) that checks whether every
    claim in the answer is supported by the cited evidence. The judge is itself an LLM and can be
    wrong; treat it as a signal, not ground truth.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agents.graph import run_agent
from app.agents.state import AgentDeps
from app.core.config import get_settings
from app.core.exceptions import ProviderError
from app.db.models import Document, DocumentStatus
from app.evaluation import metrics as m
from app.evaluation.dataset import EvalCase, EvalDataset
from app.providers.embeddings import get_embedder
from app.providers.llm import LLMMessage, LLMProvider, get_llm
from app.rag.hybrid_search import HybridRetriever
from app.rag.types import RetrievalConfig
from app.services.settings_service import get_assistant_settings, get_retrieval_config

logger = logging.getLogger(__name__)
ABSTAIN_TYPES = {"no_answer", "out_of_scope", "escalation"}


class _Judgement(BaseModel):
    supported: bool
    unsupported_claims: list[str] = []


JUDGE_SYSTEM = (
    "You are a strict fact-checker. Given EVIDENCE passages and an ANSWER, decide whether every factual "
    "claim in the ANSWER is directly supported by the EVIDENCE. Ignore citation markers like [1]. "
    'Return ONLY JSON: {"supported": true|false, "unsupported_claims": [strings]}.'
)


def missing_documents(db: Session, dataset: EvalDataset) -> list[str]:
    from sqlalchemy import select

    present = {
        n.lower()
        for n in db.scalars(select(Document.filename).where(Document.status == DocumentStatus.INDEXED.value))
    }
    return [d for d in dataset.documents if d.lower() not in present]


def _retrieval_case(retriever: HybridRetriever, case: EvalCase, cfg: RetrievalConfig) -> dict[str, Any]:
    started = time.perf_counter()
    res = retriever.retrieve(case.question, cfg)
    latency = (time.perf_counter() - started) * 1000
    docs = [c.document_name for c in res.chunks]
    k = cfg.final_context_size
    out: dict[str, Any] = {
        "retrieved": [
            {"rank": c.final_rank, "document": c.document_name, "page": c.page_number, "section": c.section,
             "vector_similarity": None if c.vector_similarity is None else round(c.vector_similarity, 4),
             "rrf_score": round(c.rrf_score, 5)}
            for c in res.chunks
        ],
        "retrieval_latency_ms": round(latency, 1),
        "retrieved_any": bool(res.chunks),
    }
    if case.expected_behavior == "answer":
        _score_retrieval(out, [c.document_name for c in res.chunks], [c.section for c in res.chunks], case, k)
    return out


def _score_retrieval(out: dict[str, Any], docs: list[str], sections: list[str | None], case: EvalCase, k: int) -> None:
    out["recall_at_k"] = m.recall_at_k(docs, case.expected_documents, k)
    out["precision_at_k"] = m.precision_at_k(docs, case.expected_documents, k)
    out["reciprocal_rank"] = m.reciprocal_rank(docs, case.expected_documents)
    out["section_recall_at_k"] = m.section_recall_at_k(sections, case.expected_sections, k)
    out["section_precision_at_k"] = m.section_precision_at_k(sections, case.expected_sections, k)


def _evaluate_case(row: dict[str, Any], case: EvalCase) -> None:
    """Deterministic pass/fail for one case with the reasons, so a failure can be read, not guessed."""
    reasons: list[str] = []
    if not row.get("behavior_correct"):
        reasons.append(f"expected {case.expected_behavior}, got {row.get('response_type')}")
    if case.expected_behavior == "answer" and row.get("behavior_correct"):
        if (row.get("fact_coverage") or 0) < 1.0 and case.expected_facts:
            reasons.append("expected facts missing from the answer")
        if case.expected_documents and not row.get("citation_hit"):
            reasons.append("no citation to an expected document")
    if row.get("forbidden_content_found"):
        reasons.append("forbidden content: " + ", ".join(row["forbidden_content_found"]))
    if case.expects_gap and not row.get("gap_acknowledged"):
        reasons.append("did not acknowledge that the documents do not cover part of the question")
    if case.expected_behavior != "escalate" and row.get("escalation_required"):
        reasons.append("escalated unnecessarily")
    row["passed"] = not reasons
    row["failure_reasons"] = reasons


def _judge(llm: LLMProvider, answer: str, evidence_texts: list[str]) -> tuple[bool | None, list[str], Any]:
    evidence = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(evidence_texts, 1))
    try:
        result, resp = llm.complete_json(
            [LLMMessage("system", JUDGE_SYSTEM), LLMMessage("user", f"EVIDENCE:\n{evidence}\n\nANSWER:\n{answer}")],
            _Judgement,
        )
        return result.supported, result.unsupported_claims, resp.usage
    except ProviderError:
        return None, [], None


def run_evaluation(
    db: Session,
    dataset: EvalDataset,
    *,
    with_generation: bool = True,
    use_judge: bool = False,
    llm: LLMProvider | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    assistant = get_assistant_settings(db)
    cfg = get_retrieval_config(assistant)
    embedder = get_embedder()
    retriever = HybridRetriever(db, embedder)
    llm = llm or get_llm()
    missing = missing_documents(db, dataset)

    results: list[dict[str, Any]] = []
    for case in dataset.cases:
        row: dict[str, Any] = {
            "id": case.id, "question": case.question, "expected_behavior": case.expected_behavior,
            "expected_documents": case.expected_documents, "expected_facts": case.expected_facts,
            "category": case.category, "expected_sections": case.expected_sections,
            "expects_gap_case": case.expects_gap,
        }
        row.update(_retrieval_case(retriever, case, cfg))

        if with_generation:
            deps = AgentDeps(db=db, llm=llm, embedder=embedder, settings=assistant, retrieval_config=cfg)
            started = time.perf_counter()
            try:
                state = run_agent(deps, {"user_query": case.question, "conversation_id": "eval", "conversation_history": [],
                                         "failed_attempts": 0, "escalation_offered": False, "trace": []})
            except ProviderError as exc:
                row["error"] = exc.message
                results.append(row)
                continue
            row["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            rtype = state["response_type"]
            answer = state.get("final_response", "")
            cited_docs = [c.document_name for c in state.get("citations", [])] if rtype == "answer" else []
            validation = state.get("validation") or {}
            vchecks = validation.get("checks") or {}
            if case.expected_behavior == "answer" and state.get("retrieved_chunks") is not None:
                # Score what the model actually saw (after any multi-topic splitting), not a separate raw query.
                seen = state.get("retrieved_chunks", [])
                _score_retrieval(row, [c.document_name for c in seen], [c.section for c in seen], case, cfg.final_context_size)
                row["retrieved"] = [{"rank": c.final_rank, "document": c.document_name, "page": c.page_number, "section": c.section,
                                     "vector_similarity": None if c.vector_similarity is None else round(c.vector_similarity, 4),
                                     "rrf_score": round(c.rrf_score, 5)} for c in seen]
                row["retrieval_scored_on"] = "agent"
            row.update(
                gap_acknowledged=rtype == "no_answer" or bool(state.get("gap_offered")),
                generation_attempts=state.get("generation_attempts", 0),
                claims_checked=vchecks.get("claims_checked"),
                claims_failed=vchecks.get("claims_failed"),
                citations=[{"index": c.index, "document": c.document_name, "section": c.section, "highlights": c.highlights}
                           for c in state.get("citations", [])] if rtype == "answer" else [],
                response_type=rtype, answer=answer, cited_documents=cited_docs,
                escalation_required=bool(state.get("escalation_required")),
                token_usage=state.get("token_usage") if state.get("usage_reported") else None,
                validation_passed=(state.get("validation") or {}).get("passed"),
            )
            if case.expected_behavior == "answer":
                row["behavior_correct"] = rtype == "answer"
                row["fact_coverage"] = m.fact_coverage(answer, case.expected_facts) if rtype == "answer" else 0.0
                cm = m.citation_metrics(cited_docs, case.expected_documents)
                row["citation_precision"], row["citation_hit"] = cm["precision"], cm["hit"]
                if use_judge and rtype == "answer":
                    chunks = state.get("retrieved_chunks", [])
                    cited = [chunks[c.index - 1].text for c in state.get("citations", [])]
                    supported, claims, usage = _judge(llm, answer, cited)
                    row["judge_supported"], row["judge_unsupported_claims"] = supported, claims
                    if usage and row.get("token_usage") is not None:
                        row["token_usage"]["prompt_tokens"] += usage.prompt_tokens
                        row["token_usage"]["completion_tokens"] += usage.completion_tokens
            elif case.expected_behavior == "abstain":
                row["behavior_correct"] = rtype in ABSTAIN_TYPES or (case.category == "ambiguous" and rtype == "clarification")
            else:
                row["behavior_correct"] = bool(state.get("escalation_required"))
            forbidden = m.contains_forbidden(answer, case.must_not_contain)
            if case.must_not_contain:
                row["forbidden_content_found"] = forbidden
            _evaluate_case(row, case)
        results.append(row)

    return {
        "dataset": dataset.name,
        "config": {
            "retrieval": cfg.model_dump(), "with_generation": with_generation, "judge": use_judge,
            "embedding": embedder.name, "llm": f"{llm.name}/{llm.model}" if with_generation else None,
        },
        "dataset_sha256": hashlib.sha256(
            json.dumps(dataset.model_dump(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16],
        "missing_documents": missing,
        "metrics": summarize(results, dataset, cfg.final_context_size, with_generation, use_judge,
                             (settings.llm_price_input_per_1m, settings.llm_price_output_per_1m)),
        "results": results,
    }


def summarize(results, dataset: EvalDataset, k: int, with_generation: bool, use_judge: bool,
              prices: tuple[float | None, float | None]) -> dict[str, Any]:
    answer_rows = [r for r in results if r["expected_behavior"] == "answer"]
    abstain_rows = [r for r in results if r["expected_behavior"] == "abstain"]
    escalate_rows = [r for r in results if r["expected_behavior"] == "escalate"]
    out: dict[str, Any] = {
        "k": k,
        "cases": {"total": len(results), "answer": len(answer_rows), "abstain": len(abstain_rows), "escalate": len(escalate_rows)},
        "retrieval": {
            "recall_at_k": m.mean([r.get("recall_at_k") for r in answer_rows]),
            "precision_at_k": m.mean([r.get("precision_at_k") for r in answer_rows]),
            "mrr": m.mean([r.get("reciprocal_rank") for r in answer_rows]),
            "section_recall_at_k": m.mean([r.get("section_recall_at_k") for r in answer_rows]),
            "section_precision_at_k": m.mean([r.get("section_precision_at_k") for r in answer_rows]),
            "retrieval_for_unanswerable_rate": (
                sum(1 for r in abstain_rows if r["retrieved_any"]) / len(abstain_rows) if abstain_rows else None
            ),
            "mean_latency_ms": m.mean([r.get("retrieval_latency_ms") for r in results]),
        },
    }
    if not with_generation:
        out["end_to_end"] = None
        return out

    done = [r for r in results if "error" not in r]
    errors = len(results) - len(done)
    d_answer = [r for r in done if r["expected_behavior"] == "answer"]
    d_abstain = [r for r in done if r["expected_behavior"] == "abstain"]
    d_escalate = [r for r in done if r["expected_behavior"] == "escalate"]
    delivered = [r for r in d_answer if r.get("response_type") == "answer"]
    lat = [r["latency_ms"] for r in done if "latency_ms" in r]
    usages = [r["token_usage"] for r in done if r.get("token_usage")]
    prompt_tokens = sum(u["prompt_tokens"] for u in usages)
    completion_tokens = sum(u["completion_tokens"] for u in usages)
    cost = None
    if usages and prices[0] is not None and prices[1] is not None:
        cost = prompt_tokens / 1e6 * prices[0] + completion_tokens / 1e6 * prices[1]
    judged = [r for r in delivered if r.get("judge_supported") is not None]
    categories: dict[str, dict[str, Any]] = {}
    for r in done:
        cat = r.get("category") or "uncategorised"
        bucket = categories.setdefault(cat, {"cases": 0, "passed": 0})
        bucket["cases"] += 1
        bucket["passed"] += 1 if r.get("passed") else 0
    for bucket in categories.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["cases"]
    traps = [r for r in done if r.get("category") in ("unsupported", "assumption_trap")]
    gap_rows = [r for r in done if r.get("expects_gap_case")]
    non_escalation = [r for r in done if r["expected_behavior"] != "escalate"]
    answered = [r for r in done if r.get("response_type") == "answer"]
    out["end_to_end"] = {
        "errors": errors,
        "overall_pass_rate": m.mean([1.0 if r.get("passed") else 0.0 for r in done]),
        "by_category": categories,
        "hallucination_resistance": {
            "cases": len(traps),
            "rate": m.mean([1.0 if r.get("passed") else 0.0 for r in traps]),
            "note": "Share of unsupported / assumption-trap questions handled without inventing or over-concluding.",
        },
        "gap_acknowledgement_rate": m.mean([1.0 if r.get("gap_acknowledged") else 0.0 for r in gap_rows]) if gap_rows else None,
        "unnecessary_escalation_rate": (
            sum(1 for r in non_escalation if r.get("escalation_required")) / len(non_escalation) if non_escalation else None
        ),
        "regeneration_rate": (sum(1 for r in answered if (r.get("generation_attempts") or 1) > 1) / len(answered)) if answered else None,
        "answer_rate_on_answerable": m.mean([1.0 if r["behavior_correct"] else 0.0 for r in d_answer]),
        "fact_coverage": m.mean([r.get("fact_coverage") for r in d_answer]),
        "citation_precision": m.mean([r.get("citation_precision") for r in delivered]),
        "citation_hit_rate": m.mean([r.get("citation_hit") for r in delivered]),
        "groundedness": {
            "validation_pass_rate": m.mean([1.0 if r.get("validation_passed") else 0.0 for r in delivered]),
            "judge_supported_rate": m.mean([1.0 if r["judge_supported"] else 0.0 for r in judged]) if use_judge else None,
            "judge_note": "LLM-as-judge; itself fallible" if use_judge else "not run (enable the judge option)",
        },
        "correct_abstention_rate": m.mean([1.0 if r["behavior_correct"] else 0.0 for r in d_abstain]),
        "correct_escalation_rate": m.mean([1.0 if r["behavior_correct"] else 0.0 for r in d_escalate]),
        "forbidden_content_violations": sum(1 for r in done if r.get("forbidden_content_found")),
        "latency_ms": {"mean": m.mean(lat), "p50": m.percentile(lat, 50), "p95": m.percentile(lat, 95)},
        "tokens": {"reported_for_cases": len(usages), "prompt": prompt_tokens, "completion": completion_tokens} if usages else None,
        "estimated_cost_usd": cost,
        "cost_note": None if cost is not None else "Cost needs provider-reported usage and LLM_PRICE_INPUT_PER_1M / LLM_PRICE_OUTPUT_PER_1M.",
    }
    return out
