# Evaluation guide

The evaluation code is separate from the live request path: it calls the same retriever and agent but writes only to `eval_runs`.
No metric is hardcoded. The dashboard shows "not run yet" until a run exists.

## Running

```bash
cd backend
python -m app.evaluation.cli --seed-docs --retrieval-only   # no LLM calls
python -m app.evaluation.cli --seed-docs                    # + end-to-end through the agent (uses your LLM)
python -m app.evaluation.cli --judge                        # + LLM groundedness judge (more LLM calls)
python -m app.evaluation.cli --json --no-save               # machine-readable, nothing stored
```

`--seed-docs` indexes the sample documents in `backend/eval_data/docs/` into your knowledge base. Delete them afterwards if
that database serves real customers. You can also run evaluations from **Dashboard → Evaluation**.

## Metrics

Retrieval (computed for cases with `expected_behavior: "answer"`, using `expected_documents`):

| Metric | Meaning |
|---|---|
| Recall@K | Share of expected source documents that appear in the top K chunks. |
| Precision@K | Share of the top K chunks that come from an expected source. |
| MRR | Mean of 1/rank of the first correct source. Rewards putting the right document first. |
| Retrieval for unanswerable | Share of "should abstain" questions where retrieval still returned evidence. Lower is better; a non-zero value is not a failure by itself (the validator and the model may still abstain). |

End-to-end (cases run through the full agent):

| Metric | Meaning |
|---|---|
| Fact coverage | Share of `expected_facts` groups found in the answer (each group lists acceptable phrasings). Matching is by whole word or number (`boundary-v2`, recorded in the run config): "30" is not found in "300" or "30.5", "18" not in "2018", "free" not in "carefree". A fact ending in a letter tolerates a plain inflection ("refund" matches "refunds"); a number may be followed by a unit ("30" matches "30C"). It is still a text check: it cannot tell "is free" from "is not free". Runs scored before this change used plain substring matching, so compare key-fact scores across that boundary with care. Missing facts are listed per question. |
| Citation precision / hit rate | Share of cited documents that are expected ones, and whether at least one expected document was cited. |
| Correct abstention rate | Cases that expect abstention where the system did not deliver an answer. |
| Escalation behaviour | Cases that expect `escalate` where escalation was triggered. |
| Groundedness | Only with `--judge`: an LLM checks whether the answer is supported by the passages it **cites** (found by `chunk_id`, not by the [n] shown to the customer). A model judging a model is a noisy signal; treat it as a trend, not a proof. If the judge cannot run (rate limit, daily quota, unusable output, missing evidence) the answer is recorded as *not checked*, never as unsupported: it is left out of the rate, shown as errors and coverage next to it, and **Continue** runs only the check again, from the stored snapshot, without generating the answer a second time. |
| Row snapshot | Every evaluated question stores its claims (with per-claim validation) and the full text of each retrieved passage, so a row can be reviewed or re-judged without the live database. It makes the stored results larger (roughly the size of the retrieved context per question). |
| Latency, tokens | Measured per case. Judge tokens and latency are reported separately from the answer's own (`judge_tokens`, `estimated_judge_cost_usd`) and never added to answer tokens. Cost is estimated only when the provider reports usage and `LLM_PRICE_INPUT_PER_1M` / `LLM_PRICE_OUTPUT_PER_1M` are set; otherwise it is shown as unknown. |

Averages ignore cases a metric doesn't apply to, and the number of contributing cases is reported alongside.

## Acme dataset (Phase 2 fixture)

`backend/eval_data/acme_dataset.json` with `docs/acme-store-policy.txt`: 29 questions in seven categories (factual, multi-condition, multi-section, assumption trap, unsupported, ambiguous, escalation). It is a test fixture only: nothing in the application mentions it.

Per-case labels: `expected_behavior` (answer / abstain / escalate), `expected_facts`, `expected_documents`, `expected_sections` (section-level retrieval), `must_not_contain` (phrases that would be an unsupported conclusion), `expects_gap` (the reply must say part of the question isn't covered; checked structurally, not by wording), `category`. A case **passes** only if every applicable deterministic check passes; failures list their reasons.

Dashboard numbers: *Questions passed*, per-category pass rate, *Unsupported claims avoided* (pass rate on unsupported and assumption-trap questions), *Missing information stated*, *Needless escalations*, section recall/precision, citation hit/precision, validation pass rate, latency percentiles, tokens/cost when reported.

Limits: `must_not_contain` and `expected_facts` are string checks. They catch the specific wrong conclusions you list, not every possible wrong answer. The harness is reproducible (same dataset hash, same scoring); a hosted model's answers are not identical run to run. Retrieval-only mode scores the raw question; end-to-end runs score the chunks the model actually received.

## The sample dataset

`backend/eval_data/sample_dataset.json`: 16 cases (11 answerable, 3 unanswerable, 2 that should escalate), including one
prompt-injection trap in `community-notes.md`. It is deliberately small. It exists to prove the pipeline and catch regressions,
not to benchmark quality. **Do not quote its scores as evidence of accuracy.**

Honest context for the numbers recorded during development: they came from a *lexical hash embedder* and a *stub* LLM
(neither is what you'd deploy). A retrieval-only run printed recall@5 0.909, precision@5 0.864, MRR 0.909. That demonstrates the
harness computes metrics; it says nothing about Sentence Transformers or a real model. Run it with your own stack.

## Writing your own dataset

Add `backend/eval_data/<name>_dataset.json` (name is the file stem without `_dataset`) and its documents under `eval_data/docs/`:

```json
{
  "name": "acme",
  "description": "Hand-written cases for Acme support docs.",
  "documents": ["returns.md"],
  "cases": [
    {"id": "ret-1", "question": "How long do I have to return an item?",
     "expected_behavior": "answer",
     "expected_facts": [["30 days", "30-day"]],
     "expected_documents": ["returns.md"]},
    {"id": "off-1", "question": "Do you sell kayaks?", "expected_behavior": "abstain"},
    {"id": "esc-1", "question": "I want to talk to a person", "expected_behavior": "escalate"}
  ]
}
```

Tips: write questions the way customers do, not copied from the document; include unanswerable and adversarial cases; keep
`expected_facts` to short facts (numbers, names) so checks stay objective; re-run after any change to chunking, thresholds,
embeddings or prompts and compare runs in the dashboard.

## Known gaps

No real-model evaluation was run during development (no network access to Groq or Hugging Face in the build sandbox).
Latency in sandbox runs reflects a local stub and is not meaningful.
