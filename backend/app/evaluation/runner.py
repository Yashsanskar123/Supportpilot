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
    wrong; treat it as a signal, not ground truth. A judge that could not run is recorded as an error
    (see ``app.evaluation.judge``), never as a verdict, and is reported next to the rate as coverage.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.graph import run_agent
from app.agents.state import AgentDeps
from app.core.config import get_settings
from pydantic import ValidationError as PydanticValidationError

from app.core.exceptions import ProviderError, RateLimitError, ValidationFailed
from app.db.models import Document, DocumentStatus
from app.evaluation import metrics as m
from app.evaluation.dataset import EvalCase, EvalDataset
from app.evaluation.judge import JudgeOutcome, judge_answer, judge_failed, judge_status
from app.evaluation.snapshot import build_snapshot
from app.providers.embeddings import get_embedder
from app.providers.llm import LLMProvider, ThrottledLLM, get_llm
from app.rag.hybrid_search import HybridRetriever
from app.rag.types import RetrievalConfig
from app.services.settings_service import get_assistant_settings, get_retrieval_config

logger = logging.getLogger(__name__)
ABSTAIN_TYPES = {"no_answer", "out_of_scope", "escalation"}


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
        _score_passages(out, res.chunks, case, k)
    return out


def _score_retrieval(out: dict[str, Any], docs: list[str], sections: list[str | None], case: EvalCase, k: int) -> None:
    out["recall_at_k"] = m.recall_at_k(docs, case.expected_documents, k)
    out["precision_at_k"] = m.precision_at_k(docs, case.expected_documents, k)
    out["reciprocal_rank"] = m.reciprocal_rank(docs, case.expected_documents)
    out["section_recall_at_k"] = m.section_recall_at_k(sections, case.expected_sections, k)
    out["section_precision_at_k"] = m.section_precision_at_k(sections, case.expected_sections, k)


def _score_passages(
    out: dict[str, Any],
    chunks: list,
    case: EvalCase,
    k: int,
) -> None:
    scores = m.passage_relevance_scores(
        [chunk.text for chunk in chunks],
        case.expected_evidence,
        k,
    )

    out["passage_recall_at_k"] = scores["recall"]
    out["passage_precision_at_k"] = scores["precision"]
    out["passage_mrr"] = scores["mrr"]

    for item, chunk in zip(out.get("retrieved", []), chunks):
        if case.expected_evidence:
            item["passage_relevant"] = any(
                any(
                    m._norm(variant) in m._norm(chunk.text)
                    for variant in variants
                )
                for variants in case.expected_evidence
            )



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


def _apply_judge(row: dict[str, Any], outcome: JudgeOutcome) -> None:
    """Record a judge outcome. The flat ``judge_supported`` / ``judge_unsupported_claims`` keys are kept for older
    readers and are None / empty unless the judge actually answered, so a failure can never read as a verdict."""
    row["judge"] = outcome.to_row()
    row["judge_supported"] = outcome.supported if outcome.status == "ok" else None
    row["judge_unsupported_claims"] = outcome.unsupported_claims if outcome.status == "ok" else []


def apply_retrieval_overrides(cfg: RetrievalConfig, overrides: dict[str, Any] | None) -> RetrievalConfig:
    """The saved retrieval settings with some fields replaced for ONE run. Unknown or invalid fields are refused."""
    if not overrides:
        return cfg
    unknown = sorted(set(overrides) - set(RetrievalConfig.model_fields))
    if unknown:
        raise ValidationFailed(f"Unknown retrieval setting(s): {', '.join(unknown)}.")
    try:
        return RetrievalConfig(**{**cfg.model_dump(), **overrides})
    except PydanticValidationError as exc:
        raise ValidationFailed(f"Invalid retrieval override: {exc.errors()[0]['loc'][0]}: {exc.errors()[0]['msg']}.") from exc


def pace_llm(llm: LLMProvider, on_wait: Callable[[float, str], None] | None = None) -> LLMProvider:
    """Wrap a rate-limited remote provider so evaluation paces itself. Local / scripted providers are left alone."""
    if isinstance(llm, ThrottledLLM) or llm.name != "groq":
        return llm
    s = get_settings()
    return ThrottledLLM(llm, rpm=s.eval_rpm_limit, tpm=s.eval_tpm_limit, max_retries=s.eval_max_retries, on_wait=on_wait)


def _run_agent_recovering(deps: AgentDeps, llm: LLMProvider, case: EvalCase, case_retries: int):
    """Run the agent for one question. A question whose LLM calls hit an unrecovered 429 is NOT scored (some node
    may have swallowed the error and degraded the answer, which would pollute the metrics): it is cooled down and
    retried whole. Returns (state, error); ``error`` is a RateLimitError when the question could not be run."""
    throttle = llm if isinstance(llm, ThrottledLLM) else None
    for attempt in range(case_retries + 1):
        if throttle:
            throttle.unrecovered = None
        try:
            state = run_agent(deps, {"user_query": case.question, "conversation_id": "eval", "conversation_history": [],
                                     "failed_attempts": 0, "escalation_offered": False, "trace": []})
        except RateLimitError as exc:
            err: RateLimitError | None = exc
        except ProviderError:
            raise
        else:
            err = throttle.unrecovered if throttle else None
            if err is None:
                return state, None
        if err.daily_limit or attempt >= case_retries or throttle is None:
            return None, err
        throttle._pause(65.0, f"cooling down after rate limit, retrying question {case.id} ({attempt + 1}/{case_retries})")
    return None, err


def run_evaluation(
    db: Session,
    dataset: EvalDataset,
    *,
    with_generation: bool = True,
    use_judge: bool = False,
    llm: LLMProvider | None = None,
    on_progress: Callable[[int, int, list[dict[str, Any]]], None] | None = None,
    on_wait: Callable[[float, str], None] | None = None,
    keep: dict[str, dict[str, Any]] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    retrieval_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``keep``: finished rows from an earlier attempt of the same run (case id -> row). Those questions are not
    run again, so a run cut short by a daily quota can be finished later without paying for them twice."""
    settings = get_settings()
    assistant = get_assistant_settings(db)
    # Evaluation measures what live chat does, so it uses the same saved retrieval settings. An experiment overrides
    # specific fields EXPLICITLY; the overrides are recorded in the run and shown on the results page.
    cfg = apply_retrieval_overrides(get_retrieval_config(assistant), retrieval_overrides)
    embedder = get_embedder()
    # Only this dataset's own documents are searched, so other uploaded material (another company's policy) cannot
    # leak into the answers or skew the metrics. No documents listed = search everything.
    scope_ids = (
        list(db.scalars(select(Document.id).where(Document.filename.in_(dataset.documents)))) if dataset.documents else None
    )
    retriever = HybridRetriever(db, embedder, document_ids=scope_ids)
    llm = pace_llm(llm or get_llm(), on_wait) if with_generation else (llm or get_llm())
    missing = missing_documents(db, dataset)

    results: list[dict[str, Any]] = []
    stopped_reason: str | None = None
    cancelled = False
    total = len(dataset.cases)
    for case in dataset.cases:
        if is_cancelled and is_cancelled():
            cancelled = True
            break
        if keep and case.id in keep:
            kept_row = keep[case.id]
            if use_judge and with_generation and judge_failed(kept_row) and not stopped_reason:
                # The answer was fine, only its judge failed: run just the judge again, from the stored snapshot.
                kept_row = dict(kept_row)
                outcome = judge_answer(llm, kept_row.get("answer", ""), kept_row.get("snapshot"), retries=settings.eval_case_retries)
                _apply_judge(kept_row, outcome)
                if outcome.daily_limit:
                    stopped_reason = outcome.error
            results.append(kept_row)
            if on_progress:
                on_progress(len(results), total, results)
            continue
        row: dict[str, Any] = {
            "id": case.id, "question": case.question, "expected_behavior": case.expected_behavior,
            "expected_documents": case.expected_documents, "expected_facts": case.expected_facts,
            "category": case.category, "expected_sections": case.expected_sections,
            "expects_gap_case": case.expects_gap,
        }
        row.update(_retrieval_case(retriever, case, cfg))  # local, no LLM: still scored for cases not run below

        if with_generation and stopped_reason:  # a spent daily quota: do not burn the remaining cases against it
            row["error"] = f"Not run: {stopped_reason}"
            results.append(row)
            if on_progress:
                on_progress(len(results), total, results)
            continue

        if with_generation:
            deps = AgentDeps(db=db, llm=llm, embedder=embedder, settings=assistant, retrieval_config=cfg, document_ids=scope_ids)
            started = time.perf_counter()
            waited_before = getattr(llm, "waited_s", 0.0)
            try:
                state, rate_error = _run_agent_recovering(deps, llm, case, settings.eval_case_retries)
            except ProviderError as exc:
                row["error"] = exc.message
                results.append(row)
                if on_progress:
                    on_progress(len(results), total, results)
                continue
            if state is None:
                row["error"] = rate_error.message
                if rate_error.daily_limit:
                    stopped_reason = rate_error.message
                results.append(row)
                if on_progress:
                    on_progress(len(results), total, results)
                continue
            # Why the assistant did what it did - recorded for EVERY question, so a decline can be explained.
            val = state.get("validation") or {}
            row["diagnostics"] = {
                "trace": state.get("trace"),
                "decline_reason": state.get("escalation_reason"),
                "validation_issues": val.get("issues") or val.get("dropped_issues") or [],
                "partial_answer": bool((val.get("checks") or {}).get("partial")),
                "draft_flags": state.get("draft_flags"),
                "draft_claims": state.get("draft_claims"),
                "draft_gap": state.get("draft_gap"),
                # What the model was actually given: the searches that ran and the passages that came back.
                "searches": (state.get("retrieval_diagnostics") or {}).get("searches"),
                "evidence": [{"document": c.document_name, "section": c.section} for c in state.get("retrieved_chunks", [])],
            }
            row["snapshot"] = build_snapshot(state)  # claims + full passage text, so the row is self-contained
            # Time spent deliberately waiting for the rate limit is not the assistant's latency.
            waited = getattr(llm, "waited_s", 0.0) - waited_before
            row["latency_ms"] = round((time.perf_counter() - started - waited) * 1000, 1)
            if waited:
                row["throttle_wait_ms"] = round(waited * 1000, 1)
            rtype = state["response_type"]
            answer = state.get("final_response", "")
            cited_docs = [c.document_name for c in state.get("citations", [])] if rtype == "answer" else []
            validation = state.get("validation") or {}
            vchecks = validation.get("checks") or {}
            if case.expected_behavior == "answer" and state.get("retrieved_chunks") is not None:
                # Score what the model actually saw (after any multi-topic splitting), not a separate raw query.
                seen = state.get("retrieved_chunks", [])
                _score_retrieval(row, [c.document_name for c in seen], [c.section for c in seen], case, cfg.final_context_size)
                _score_passages(row, seen, case, cfg.final_context_size)
                row["retrieved"] = [{"rank": c.final_rank, "document": c.document_name, "page": c.page_number, "section": c.section,
                                     "vector_similarity": None if c.vector_similarity is None else round(c.vector_similarity, 4),
                                     "rrf_score": round(c.rrf_score, 5)} for c in seen]
                row["retrieval_scored_on"] = "agent"
            row.update(
                gap_acknowledged=rtype == "no_answer" or bool(state.get("gap_offered")),
                generation_attempts=state.get("generation_attempts", 0),
                claims_checked=vchecks.get("claims_checked"),
                claims_failed=vchecks.get("claims_failed"),
                citations=[{"index": c.index, "chunk_id": c.chunk_id, "document": c.document_name, "section": c.section,
                            "highlights": c.highlights}
                           for c in state.get("citations", [])] if rtype == "answer" else [],
                response_type=rtype, answer=answer, cited_documents=cited_docs,
                escalation_required=bool(state.get("escalation_required")),
                token_usage=state.get("token_usage") if state.get("usage_reported") else None,
                validation_passed=(state.get("validation") or {}).get("passed"),
            )
            if case.expected_behavior == "answer":
                row["behavior_correct"] = rtype == "answer"
                row["fact_coverage"] = m.fact_coverage(answer, case.expected_facts) if rtype == "answer" else 0.0
                if case.expected_facts:
                    row["facts_missing"] = m.facts_missing(answer, case.expected_facts) if rtype == "answer" else [
                        (f if isinstance(f, str) else f[0]) for f in case.expected_facts]
                cm = m.citation_metrics(cited_docs, case.expected_documents)
                row["citation_precision"], row["citation_hit"] = cm["precision"], cm["hit"]
                if use_judge and rtype == "answer":
                    # Judged against the passages the answer actually cites, found through chunk_id (the [n] shown to
                    # the customer is a display number and is NOT an index into the retrieved list).
                    outcome = judge_answer(llm, answer, row["snapshot"], retries=settings.eval_case_retries)
                    _apply_judge(row, outcome)
                    if outcome.daily_limit:
                        stopped_reason = outcome.error  # same as a spent quota on a question: stop, keep what is done
            elif case.expected_behavior == "abstain":
                row["behavior_correct"] = rtype in ABSTAIN_TYPES or (case.category == "ambiguous" and rtype == "clarification")
            else:
                row["behavior_correct"] = bool(state.get("escalation_required"))
            # The "not specified" note says what the documents do NOT cover, so it can legitimately repeat the
            # customer's wording ("our documents do not say whether express shipping is free"). Only the claims,
            # which are what the assistant asserts, are checked for forbidden statements.
            asserted = answer.split("\n\n")[0] if state.get("gap_offered") else answer
            forbidden = m.contains_forbidden(asserted, case.must_not_contain)
            if case.must_not_contain:
                row["forbidden_content_found"] = forbidden
            _evaluate_case(row, case)
        results.append(row)
        if on_progress:
            on_progress(len(results), total, results)

    cancelled = cancelled or (len(results) < total and bool(is_cancelled and is_cancelled()))
    judge_errors = sum(1 for r in results if judge_failed(r))
    metrics = summarize(results, dataset, cfg.final_context_size, with_generation, use_judge,
                        (settings.llm_price_input_per_1m, settings.llm_price_output_per_1m))
    completed_cases = sum(1 for r in results if not r.get("error"))
    metrics.update(
        partial=bool(cancelled or stopped_reason or judge_errors),
        cancelled=cancelled,
        completed_cases=completed_cases,
        total_cases=total,
    )
    return {
        "dataset": dataset.name,
        "config": {
            "retrieval": cfg.model_dump(), "retrieval_overrides": retrieval_overrides or {},
            "with_generation": with_generation, "judge": use_judge,
            "fact_match": m.FACT_MATCH_VERSION,
            "embedding": embedder.name, "llm": f"{llm.name}/{llm.model}" if with_generation else None,
        },
        "dataset_sha256": hashlib.sha256(
            json.dumps(dataset.model_dump(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16],
        "missing_documents": missing,
        "incomplete_reason": "Evaluation cancelled by user" if cancelled else stopped_reason or (
            f"{judge_errors} answer(s) could not be checked by the AI groundedness check. Their other scores are complete; "
            "Continue runs only the check again." if judge_errors else None),
        "cancelled": cancelled,
        "rate_limit_retries": getattr(llm, "rate_limit_retries", 0),
        "metrics": metrics,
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
            "nonempty_retrieval_rate_on_abstain_cases": (
                sum(1 for r in abstain_rows if r["retrieved_any"]) / len(abstain_rows)
                if abstain_rows else None
            ),
            "mean_latency_ms": m.mean([r.get("retrieval_latency_ms") for r in results]),
            "passage_recall_at_k": m.mean(
                [r.get("passage_recall_at_k") for r in answer_rows]
            ),
            "passage_precision_at_k": m.mean(
                [r.get("passage_precision_at_k") for r in answer_rows]
            ),
            "passage_mrr": m.mean(
                [r.get("passage_mrr") for r in answer_rows]
            ),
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
    # The judge's own usage is reported on its own line: it is not part of what answering a question costs.
    judge_rows = [r["judge"] for r in delivered if r.get("judge")]
    judge_usages = [j["token_usage"] for j in judge_rows if j.get("token_usage")]
    judge_prompt = sum(u["prompt_tokens"] for u in judge_usages)
    judge_completion = sum(u["completion_tokens"] for u in judge_usages)
    priced = prices[0] is not None and prices[1] is not None
    cost = judge_cost = None
    if usages and priced:
        cost = prompt_tokens / 1e6 * prices[0] + completion_tokens / 1e6 * prices[1]
    if judge_usages and priced:
        judge_cost = judge_prompt / 1e6 * prices[0] + judge_completion / 1e6 * prices[1]
    judged = [r for r in delivered if judge_status(r) == "ok"]
    judge_errors = [r for r in delivered if judge_status(r) == "error"]
    judge_unavailable = [r for r in delivered if judge_status(r) == "unavailable"]
    judge_lat = [j["latency_ms"] for j in judge_rows if j.get("latency_ms") is not None and j.get("status") == "ok"]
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
            "judge_supported_rate": m.mean([1.0 if r["judge_supported"] else 0.0 for r in judged]) if use_judge and judged else None,
            "judge_note": "LLM-as-judge; itself fallible" if use_judge else "not run (enable the judge option)",
            # How much of the rate above rests on real verdicts: answers whose judge failed are not in the rate.
            "judge": {
                "evaluated": len(judged), "errors": len(judge_errors), "delivered_answers": len(delivered),
                "unavailable": len(judge_unavailable),
                "coverage": len(judged) / len(delivered) if delivered else None,
                "unsupported_answers": sum(1 for r in judged if not r["judge_supported"]),
                "latency_ms_p50": m.percentile(judge_lat, 50),
            } if use_judge else None,
        },
        "correct_abstention_rate": m.mean([1.0 if r["behavior_correct"] else 0.0 for r in d_abstain]),
        "correct_escalation_rate": m.mean([1.0 if r["behavior_correct"] else 0.0 for r in d_escalate]),
        "forbidden_content_violations": sum(1 for r in done if r.get("forbidden_content_found")),
        "latency_ms": {"mean": m.mean(lat), "p50": m.percentile(lat, 50), "p95": m.percentile(lat, 95)},
        "tokens": {"reported_for_cases": len(usages), "prompt": prompt_tokens, "completion": completion_tokens} if usages else None,
        "judge_tokens": {"calls": len(judge_usages), "prompt": judge_prompt, "completion": judge_completion} if judge_usages else None,
        "estimated_cost_usd": cost,
        "estimated_judge_cost_usd": judge_cost,
        "cost_note": None if cost is not None else "Cost needs provider-reported usage and LLM_PRICE_INPUT_PER_1M / LLM_PRICE_OUTPUT_PER_1M.",
    }
    return out
