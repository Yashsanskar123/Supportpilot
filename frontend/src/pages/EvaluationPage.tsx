import { FlaskConical, Play } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";
import { Badge, Button, EmptyState, ErrorState, InlineError, Notice, PageHeader, Panel, Spinner, StatusBadge, Toggle } from "../components/ui";
import { useCancelEval, useContinueEval, useEvalDatasets, useEvalRun, useEvalRuns, useSeedDataset, useStartEval } from "../hooks/queries";
import type { EvalMetrics, EvalRunSummary, EvalSnapshot } from "../types/api";
import { caseChanges, comparabilityWarnings, formatChange, formatValue, metricRows, verdict } from "../utils/compare";
import { cx, formatDateTime, ms, num, pct } from "../utils/format";

export default function EvaluationPage() {
  const datasets = useEvalDatasets();
  const runs = useEvalRuns();
  const start = useStartEval();
  const seed = useSeedDataset();
  const [withGen, setWithGen] = useState(true);
  const [judge, setJudge] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [datasetName, setDatasetName] = useState<string | null>(null);

  const ds = datasets.data?.find((d) => d.name === datasetName) ?? datasets.data?.[0];
  const latest = runs.data?.find((r) => r.status === "completed" || r.status === "failed") ?? runs.data?.[0];
  const activeId = selected ?? latest?.id ?? null;
  const run = useEvalRun(activeId);

  return (
    <>
      <PageHeader title="Evaluation" description="Measures how well retrieval and answers perform on labelled questions. Nothing here is shown until you run it." />

      <Panel className="mb-8 p-5">
        {datasets.isLoading ? <Spinner /> : datasets.error ? <ErrorState error={datasets.error} onRetry={datasets.refetch} /> : !ds ? (
          <EmptyState title="No evaluation datasets found">Add a *_dataset.json file to backend/eval_data. See docs/evaluation.md.</EmptyState>
        ) : (
          <div className="space-y-4">
            {datasets.data!.length > 1 && (
              <div role="radiogroup" aria-label="Dataset" className="flex flex-wrap gap-2">
                {datasets.data!.map((d) => (
                  <button key={d.name} role="radio" aria-checked={d.name === ds.name} onClick={() => setDatasetName(d.name)}
                    className={cx("rounded border px-3 py-1.5 text-sm", d.name === ds.name ? "border-harbor bg-harbor-tint font-medium text-harbor-dark" : "border-line bg-surface text-ink-soft hover:bg-paper")}>
                    {d.name} <span className="text-xs text-ink-faint">{d.cases} questions</span>
                  </button>
                ))}
              </div>
            )}
            <div>
              <h2 className="font-semibold">Dataset: {ds.name}</h2>
              <p className="mt-0.5 max-w-2xl text-sm text-ink-soft">{ds.description} {ds.cases} labelled questions.</p>
            </div>
            {ds.missing_documents.length > 0 && (
              <div className="rounded border border-flag-line bg-flag-tint p-3 text-sm">
                <p className="font-medium text-flag">{ds.missing_documents.length} of {ds.documents.length} dataset documents aren't in your knowledge base</p>
                <p className="mt-1 text-ink-soft">Results will score low until they are indexed: {ds.missing_documents.join(", ")}.</p>
                <p className="mt-1 text-ink-soft">Adding the sample documents puts demo content in your knowledge base. Delete them afterwards if you don't want customers to get answers from them.</p>
                <Button className="mt-2.5" onClick={() => seed.mutate(ds.name)} loading={seed.isPending}>Add sample documents</Button>
                <div className="mt-2"><InlineError error={seed.error} /></div>
              </div>
            )}
            {seed.isSuccess && seed.data.added.length > 0 && <Notice>Added {seed.data.added.length} sample documents.</Notice>}
            <div className="grid gap-4 sm:grid-cols-2">
              <Toggle checked={withGen} onChange={setWithGen} label="Include generated answers" hint="Calls your language model once per question. Turn off to test retrieval only, at no cost." />
              <Toggle checked={judge} onChange={setJudge} label="Add AI groundedness check" hint="One extra model call per answer. The judge is a model too, so treat it as a signal." />
            </div>
            <Button variant="primary" loading={start.isPending || runs.data?.some((r) => r.status === "running")} onClick={() => start.mutate({ dataset: ds.name, with_generation: withGen, judge: withGen && judge }, { onSuccess: (r) => setSelected(r.id) })}>
              <Play className="h-4 w-4" aria-hidden /> Run evaluation
            </Button>
            <InlineError error={start.error} />
          </div>
        )}
      </Panel>

      {runs.isLoading ? <Spinner /> : runs.error ? <ErrorState error={runs.error} onRetry={runs.refetch} /> : runs.data!.length === 0 ? (
        <Panel><EmptyState icon={<FlaskConical className="h-7 w-7" aria-hidden />} title="Evaluation hasn't been run yet">There are no results to show. Run the evaluation above to measure retrieval and answer quality on your documents.</EmptyState></Panel>
      ) : (
        <div className="grid gap-8 lg:grid-cols-[1fr_260px]">
          <div className="min-w-0 order-2 lg:order-1">
            {run.isLoading ? <Spinner /> : run.error ? <ErrorState error={run.error} /> : run.data && (
              <div className="space-y-8">
                {run.data.status === "completed" && <CompareSection key={run.data.id} run={run.data} runs={runs.data!} />}
                <RunDetail run={run.data} />
              </div>
            )}
          </div>
          <aside className="order-1 lg:order-2">
            <h2 className="mb-2 text-base font-semibold">Run history</h2>
            <ul className="divide-y divide-line rounded-lg border border-line bg-surface">
              {runs.data!.map((r) => (
                <li key={r.id}>
                  <button onClick={() => setSelected(r.id)} aria-current={r.id === activeId} className={cx("block w-full px-3 py-2.5 text-left hover:bg-paper", r.id === activeId && "bg-harbor-tint/60")}>
                    <span className="flex items-center justify-between gap-2"><span className="text-sm font-medium">{formatDateTime(r.created_at)}</span><StatusBadge status={r.status} /></span>
                    <span className="text-xs text-ink-faint">{r.dataset} · {r.config.with_generation === false ? "Retrieval only" : "With answers"}</span>
                  </button>
                </li>
              ))}
            </ul>
          </aside>
        </div>
      )}
    </>
  );
}

function CompareSection({ run, runs }: { run: NonNullable<ReturnType<typeof useEvalRun>["data"]>; runs: EvalRunSummary[] }) {
  const [otherId, setOtherId] = useState("");
  const options = runs.filter((r) => r.id !== run.id && r.status === "completed" && r.metrics);
  const other = useEvalRun(otherId || null);
  if (options.length === 0) return null;

  const base = other.data;
  const ready = base && base.status === "completed" && base.metrics && run.metrics;
  const rows = ready ? metricRows(base.metrics!, run.metrics!) : [];
  const changes = ready ? caseChanges(base.results, run.results) : null;
  const warnings = ready ? comparabilityWarnings(base, run) : [];
  const label = (r: EvalRunSummary) => {
    const p = r.metrics?.end_to_end?.overall_pass_rate;
    return `${formatDateTime(r.created_at)} · ${r.dataset}${typeof p === "number" ? ` · ${pct(p)} passed` : ""}`;
  };

  return (
    <section aria-labelledby="compare-h">
      <h2 id="compare-h" className="mb-2 text-base font-semibold">Compare with another run</h2>
      <Panel className="p-4">
        <label className="block text-sm text-ink-soft" htmlFor="compare-with">Did a change help? Pick an earlier run to compare this one against.</label>
        <select id="compare-with" value={otherId} onChange={(e) => setOtherId(e.target.value)} className="mt-2 w-full max-w-xl rounded border border-line bg-surface px-3 py-2 text-sm">
          <option value="">Choose a run…</option>
          {options.map((r) => <option key={r.id} value={r.id}>{label(r)}</option>)}
        </select>
        {otherId && other.isLoading && <div className="mt-4"><Spinner /></div>}
        {otherId && other.error && <div className="mt-4"><InlineError error={other.error} /></div>}
        {ready && changes && (
          <div className="mt-5 space-y-5">
            {warnings.map((w) => <p key={w} className="rounded bg-flag-tint px-3 py-2 text-sm text-flag">{w}</p>)}
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <caption className="sr-only">Metrics of the compared run and this run</caption>
                <thead>
                  <tr className="border-b border-line text-left text-xs text-ink-faint">
                    <th scope="col" className="py-2 pr-3 font-medium">Metric</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">Compared run</th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">This run</th>
                    <th scope="col" className="py-2 pl-3 text-right font-medium">Change</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {rows.map((r) => {
                    const v = verdict(r);
                    return (
                      <tr key={r.label}>
                        <th scope="row" className="py-2 pr-3 text-left font-normal">{r.label}</th>
                        <td className="px-3 py-2 text-right tabular-nums text-ink-soft">{formatValue(r.a, r.unit)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{formatValue(r.b, r.unit)}</td>
                        <td className={cx("py-2 pl-3 text-right tabular-nums", v === "better" && "font-medium text-ok", v === "worse" && "font-medium text-bad", v !== "better" && v !== "worse" && "text-ink-faint")}>
                          {formatChange(r)}{v === "better" ? " (better)" : v === "worse" ? " (worse)" : ""}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <ChangeList title="Now passing" tone="ok" items={changes.fixed} empty="No question went from failing to passing." />
              <ChangeList title="Now failing" tone="bad" items={changes.broke} empty="No question went from passing to failing." />
            </div>
          </div>
        )}
      </Panel>
    </section>
  );
}

function ChangeList({ title, tone, items, empty }: { title: string; tone: "ok" | "bad"; items: { id: string; question: string }[]; empty: string }) {
  return (
    <div>
      <h3 className={cx("text-sm font-medium", tone === "ok" ? "text-ok" : "text-bad")}>{title} ({items.length})</h3>
      {items.length === 0 ? <p className="mt-1 text-xs text-ink-faint">{empty}</p> : (
        <ul className="mt-1 space-y-1 text-sm">
          {items.map((c) => <li key={c.id}>{c.question}</li>)}
        </ul>
      )}
    </div>
  );
}

function RunDetail({ run }: { run: NonNullable<ReturnType<typeof useEvalRun>["data"]> }) {
  const cancel = useCancelEval();
  const resume = useContinueEval();
  if (run.status === "running") {
    const pr = run.config.progress;
    return (
      <Panel>
        <Spinner label={pr ? `Running evaluation: ${pr.done} of ${pr.total} questions done` : "Running evaluation"} />
        {pr?.waiting_s ? (
          <p className="mt-2 text-sm text-ink-soft">
            Pacing requests to stay under the API rate limit (waiting ~{pr.waiting_s}s). This is expected; the run continues on its own.
          </p>
        ) : null}
        <div className="mt-4 flex justify-center">
          <Button variant="danger" onClick={() => cancel.mutate(run.id)} loading={cancel.isPending || run.cancel_requested} disabled={run.cancel_requested}>
            {run.cancel_requested ? "Cancellation requested…" : "Stop evaluation"}
          </Button>
        </div>
        <InlineError error={cancel.error} />
      </Panel>
    );
  }
  if (run.status === "failed") return <InlineError error={new Error(run.error ?? "Evaluation failed.")} />;
  const m = run.metrics as EvalMetrics;
  const missing = run.config.missing_documents ?? [];
  const incomplete = run.error;
  return (
    <div className="space-y-8">
      {run.status === "cancelled" && (
        <Notice tone="bad">Evaluation cancelled. Showing partial metrics for {m.completed_cases ?? run.results.length} of {m.total_cases ?? run.results.length} questions.</Notice>
      )}
      {incomplete && (
        <div className="space-y-2">
          <Notice tone="bad">This run is incomplete: {incomplete} Questions that were not run are shown as errors below; the scores cover only the questions that ran.</Notice>
          <div className="flex flex-wrap items-center gap-3">
            <Button variant="primary" onClick={() => resume.mutate(run.id)} loading={resume.isPending}>
              {run.status === "cancelled" ? "Continue unfinished questions" : "Continue this run"}
            </Button>
            <span className="text-sm text-ink-soft">Runs only the questions that did not finish, so questions already answered are not run again. If the API's daily limit was the problem, wait until it resets first.</span>
          </div>
          <InlineError error={resume.error} />
        </div>
      )}
      {Object.keys(run.config.retrieval_overrides ?? {}).length > 0 && (
        <Notice tone="bad">
          Experiment: this run used retrieval settings that differ from the saved ones ({Object.entries(run.config.retrieval_overrides ?? {}).map(([k, v]) => `${k} = ${String(v)}`).join(", ")}). It does not describe live chat.
        </Notice>
      )}
      {missing.length > 0 && <Notice tone="bad">This run was missing {missing.length} dataset document(s): {missing.join(", ")}. Scores are not representative.</Notice>}

      <section>
        <h2 className="mb-1 text-base font-semibold">Retrieval – Document-Level</h2>
        <p className="mb-3 text-sm text-ink-soft">Measured over {m.cases.answer} answerable questions at K = {m.k}, matching on document.</p>
        <Panel><dl className="grid grid-cols-2 divide-line sm:grid-cols-4 sm:divide-x">
          <Metric label={`Recall@${m.k}`} value={pct(m.retrieval.recall_at_k)} hint="Expected documents that were retrieved" />
          <Metric label={`Precision@${m.k}`} value={pct(m.retrieval.precision_at_k)} hint="Retrieved passages from expected documents" />
          <Metric label="Mean reciprocal rank" value={num(m.retrieval.mrr)} hint="1 means the right document ranked first" />
          <Metric label="Mean search time" value={ms(m.retrieval.mean_latency_ms)} />
        </dl></Panel>
        {m.retrieval.section_recall_at_k != null && (
          <Panel className="mt-3"><dl className="grid grid-cols-2 divide-line sm:grid-cols-4 sm:divide-x">
            <Metric label={`Section recall@${m.k}`} value={pct(m.retrieval.section_recall_at_k)} hint="Needed sections that reached the model" />
            <Metric label={`Section precision@${m.k}`} value={pct(m.retrieval.section_precision_at_k)} hint="Retrieved passages from needed sections" />
          </dl></Panel>
        )}
        <p className="mt-2 text-xs text-ink-faint">Abstention question with at least one retrieved chunk:{" "}{pct(m.retrieval.nonempty_retrieval_rate_on_abstain_cases)}.This measures retrieval presence, not evidence relevance.</p>
      </section>

      <section>
        <h2 className="mb-1 text-base font-semibold">Passage-Level Relevance</h2>
        <p className="mb-3 text-sm text-ink-soft">Measures whether the retrieved passages contain the actual evidence concepts, not merely whether the expected document was retrieved.</p>
        <Panel><dl className="grid grid-cols-1 divide-line sm:grid-cols-3 sm:divide-x">
          <Metric label={`Passage Recall@${m.k}`} value={pct(m.retrieval.passage_recall_at_k)} hint="Expected evidence concepts found in the top retrieved passages" />
          <Metric label={`Passage Precision@${m.k}`} value={pct(m.retrieval.passage_precision_at_k)} hint="Retrieved passages containing relevant evidence" />
          <Metric label="Passage MRR" value={num(m.retrieval.passage_mrr)} hint="Rank of the first passage containing relevant evidence" />
        </dl></Panel>
      </section>

      {m.end_to_end ? (
        <section>
          <h2 className="mb-1 text-base font-semibold">Answers</h2>
          <p className="mb-3 text-sm text-ink-soft">Full assistant run on every question{m.end_to_end.errors ? `, with ${m.end_to_end.errors} provider error(s)` : ""}. A question passes only if every deterministic check on it passes.</p>
          <Panel className="mb-3"><dl className="grid grid-cols-2 divide-line sm:grid-cols-4 sm:divide-x">
            <Metric label="Questions passed" value={pct(m.end_to_end.overall_pass_rate)} hint="Behaviour, facts, citations and forbidden content" />
            <Metric label="Unsupported claims avoided" value={pct(m.end_to_end.hallucination_resistance?.rate)} hint={m.end_to_end.hallucination_resistance ? `${m.end_to_end.hallucination_resistance.cases} unsupported or assumption-trap questions` : undefined} />
            <Metric label="Missing information stated" value={pct(m.end_to_end.gap_acknowledgement_rate)} hint="Says what the documents don't cover" />
            <Metric label="Needless escalations" value={pct(m.end_to_end.unnecessary_escalation_rate)} hint="Lower is better" />
          </dl></Panel>
          {m.end_to_end.by_category && Object.keys(m.end_to_end.by_category).length > 0 && (
            <Panel className="mb-3 overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="border-b border-line text-left text-ink-soft"><th className="px-4 py-2 font-medium">Question type</th><th className="px-4 py-2 font-medium">Passed</th><th className="px-4 py-2 font-medium">Rate</th></tr></thead>
                <tbody className="divide-y divide-line">
                  {Object.entries(m.end_to_end.by_category).map(([cat, v]) => (
                    <tr key={cat}><td className="px-4 py-2">{cat.replace(/_/g, " ")}</td><td className="px-4 py-2 tabular-nums text-ink-soft">{v.passed} of {v.cases}</td><td className="px-4 py-2 tabular-nums">{pct(v.pass_rate)}</td></tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          )}
          <Panel><dl className="grid grid-cols-2 divide-line sm:grid-cols-4 sm:divide-x">
            <Metric label="Answered when it should" value={pct(m.end_to_end.answer_rate_on_answerable)} />
            <Metric label="Key facts present" value={pct(m.end_to_end.fact_coverage)} hint="Expected facts found in the answer" />
            <Metric label="Citation hit rate" value={pct(m.end_to_end.citation_hit_rate)} hint="Cites an expected document" />
            <Metric label="Citation precision" value={pct(m.end_to_end.citation_precision)} hint="Citations pointing at expected documents" />
          </dl></Panel>
          <Panel className="mt-3"><dl className="grid grid-cols-2 divide-line sm:grid-cols-4 sm:divide-x">
            <Metric label="Delivered answers passing validation" value={pct(m.end_to_end.groundedness.validation_pass_rate)} hint="The validator's delivery gate for answers that reached the user—not a measure of overall answer correctness" />
            <Metric label="AI groundedness check" value={pct(m.end_to_end.groundedness.judge_supported_rate)} hint={judgeHint(m.end_to_end.groundedness)} />
            <Metric label="Declined correctly" value={pct(m.end_to_end.correct_abstention_rate)} hint="Unanswerable questions not answered" />
            <Metric label="Escalated correctly" value={pct(m.end_to_end.correct_escalation_rate)} />
          </dl></Panel>
          <Panel className="mt-3"><dl className="grid grid-cols-2 divide-line sm:grid-cols-4 sm:divide-x">
            <Metric label="Response time (median)" value={ms(m.end_to_end.latency_ms.p50)} hint={`95th percentile ${ms(m.end_to_end.latency_ms.p95)}`} />
            <Metric label="Answer-generation tokens" value={m.end_to_end.tokens ? (m.end_to_end.tokens.prompt + m.end_to_end.tokens.completion).toLocaleString() : "n/a"} hint={m.end_to_end.tokens ? `${m.end_to_end.tokens.prompt.toLocaleString()} in, ${m.end_to_end.tokens.completion.toLocaleString()} out` : "The provider didn't report answer-generation usage"} />
            <Metric label="Answer-generation cost" value={m.end_to_end.estimated_cost_usd == null ? "n/a" : `$${m.end_to_end.estimated_cost_usd.toFixed(4)}`} hint={m.end_to_end.cost_note ?? undefined} />
            <Metric label="Forbidden content" value={String(m.end_to_end.forbidden_content_violations)} hint="Answers containing text they must not (for example, injected instructions)" />
          </dl></Panel>
          {(m.end_to_end.judge_tokens || m.end_to_end.estimated_judge_cost_usd != null) && (
            <Panel className="mt-3"><dl className="grid grid-cols-2 divide-line sm:grid-cols-2 sm:divide-x">
              <Metric label="Evaluation-judge tokens" value={m.end_to_end.judge_tokens ? (m.end_to_end.judge_tokens.prompt + m.end_to_end.judge_tokens.completion).toLocaleString() : "n/a"} hint={m.end_to_end.judge_tokens ? `${m.end_to_end.judge_tokens.calls} judge call(s); ${m.end_to_end.judge_tokens.prompt.toLocaleString()} in, ${m.end_to_end.judge_tokens.completion.toLocaleString()} out` : "The provider didn't report judge usage"} />
              <Metric label="Evaluation-judge cost" value={m.end_to_end.estimated_judge_cost_usd == null ? "n/a" : `$${m.end_to_end.estimated_judge_cost_usd.toFixed(4)}`} hint="Estimated cost of the groundedness judge only" />
            </dl></Panel>
          )}
        </section>
      ) : (
        <p className="text-sm text-ink-soft">This was a retrieval-only run, so there are no answer metrics.</p>
      )}

      <section>
        <h2 className="mb-2 text-base font-semibold">Per question</h2>
        <Panel className="overflow-x-auto">
          <table className="w-full min-w-[640px] text-sm">
            <thead><tr className="border-b border-line text-left text-ink-soft"><th className="px-4 py-2.5 font-medium">Question</th><th className="px-4 py-2.5 font-medium">Expected</th><th className="px-4 py-2.5 font-medium">Top retrieved</th><th className="px-4 py-2.5 font-medium">Outcome</th></tr></thead>
            <tbody className="divide-y divide-line">
              {run.results.map((r) => (
                <tr key={r.id} className="align-top">
                  <td className="px-4 py-3"><p>{r.question}</p>{r.category && <span className="text-xs text-ink-faint">{r.category.replace(/_/g, " ")}</span>}{r.answer && <p className="mt-1 max-w-md whitespace-pre-wrap text-xs text-ink-faint">{r.answer}</p>}</td>
                  <td className="px-4 py-3 text-ink-soft">{r.expected_behavior}{r.expected_documents.length > 0 && <span className="block text-xs text-ink-faint">{r.expected_documents.join(", ")}</span>}</td>
                  <td className="px-4 py-3 text-ink-soft">{r.retrieved[0] ? r.retrieved[0].document : <span className="text-ink-faint">nothing</span>}</td>
                  <td className="px-4 py-3">
                    {r.error ? <Badge tone="bad">Error</Badge> : r.behavior_correct === undefined ? <ReciprocalChip v={r.reciprocal_rank} /> : <Badge tone={(r.passed ?? r.behavior_correct) ? "ok" : "bad"}>{(r.passed ?? r.behavior_correct) ? "Passed" : "Failed"}</Badge>}
                    {r.failure_reasons?.map((f) => <span key={f} className="mt-1 block max-w-[16rem] text-xs text-bad">{f}</span>)}
                    {r.response_type && <span className="mt-1 block text-xs text-ink-faint">{r.response_type.replace("_", " ")}</span>}
                    {r.error && <span className="mt-1 block text-xs text-bad">{r.error}</span>}
                    {r.judge?.status === "error" && <span className="mt-1 block max-w-[16rem] text-xs font-medium text-ink-soft">Groundedness check did not run: {r.judge.error ?? "unknown error"}. Continue runs it again.</span>}
                    {r.judge?.status === "ok" && r.judge.supported === false && r.judge.unsupported_claims.map((c) => <span key={c} className="mt-1 block max-w-[16rem] text-xs text-bad">Not supported by the cited text: {c}</span>)}
                    {r.facts_missing && r.facts_missing.length > 0 && <span className="mt-1 block max-w-[16rem] text-xs text-ink-faint">Missing facts: {r.facts_missing.join("; ")}</span>}
                    {r.diagnostics?.partial_answer && <span className="mt-1 block text-xs text-ink-faint">partial answer: some claims could not be confirmed and were left out</span>}
                    {r.snapshot ? (
                      <SnapshotDetails snapshot={r.snapshot} />
                    ) : r.response_type === "answer" || r.answer !== undefined ? (
                      <details className="mt-1 max-w-[32rem] text-xs text-ink-faint">
                        <summary className="cursor-pointer">Claims & evidence details</summary>
                        <p className="mt-2">Snapshot unavailable for this historical run.</p>
                      </details>
                    ) : null}
                    {r.passed === false && r.diagnostics && (
                      <details className="mt-1 max-w-[16rem] text-xs text-ink-faint">
                        <summary className="cursor-pointer">{r.response_type === "no_answer" ? "Why it declined" : "Details"}</summary>
                        {r.diagnostics.decline_reason && <p className="mt-1">{r.diagnostics.decline_reason}</p>}
                        {r.diagnostics.validation_issues?.map((i) => <p key={i} className="mt-1">{i}</p>)}
                        {r.diagnostics.searches && <p className="mt-1">Searched: {r.diagnostics.searches.map((x) => `${x.query} (${x.found} found)`).join(" | ")}</p>}
                        {r.diagnostics.evidence && <p className="mt-1">Model saw: {r.diagnostics.evidence.map((e) => `${e.document}${e.section ? ` > ${e.section}` : ""}`).join("; ") || "nothing"}</p>}
                      </details>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </section>
    </div>
  );
}

function SnapshotDetails({ snapshot }: { snapshot: EvalSnapshot }) {
  const citedChunkIds = new Set(snapshot.citations.map((c) => c.chunk_id));
  const citedEvidence = snapshot.evidence.filter((e) => citedChunkIds.has(e.chunk_id));
  const otherEvidence = snapshot.evidence.filter((e) => !citedChunkIds.has(e.chunk_id));
  const citationFor = (chunkId: string) => snapshot.citations.filter((c) => c.chunk_id === chunkId);

  return (
    <details className="mt-1 max-w-[32rem] text-xs text-ink-faint">
      <summary className="cursor-pointer">Claims & evidence details</summary>
      <div className="mt-2 space-y-3">
        <p>Snapshot version {snapshot.version}</p>

        <section>
          <h4 className="font-medium text-ink-soft">Generated claims</h4>
          {snapshot.claims.length === 0 ? <p className="mt-1">No claims were recorded.</p> : (
            <ul className="mt-1 space-y-2">
              {snapshot.claims.map((claim, i) => (
                <li key={`${claim.text}-${i}`} className="rounded border border-line p-2">
                  <p className="text-ink">{claim.text}</p>
                  <p className="mt-1">Validation: <Badge tone={claim.passed ? "ok" : "bad"}>{claim.passed ? "Passed" : "Failed"}</Badge> · {claim.basis} · sources {claim.sources.join(", ") || "none"} · coverage {claim.coverage.toFixed(2)}</p>
                  {claim.supporting_sentence && <p className="mt-1">Supporting sentence: {claim.supporting_sentence}</p>}
                  {claim.verifier && <p className="mt-1">Verifier: {claim.verifier}</p>}
                  {claim.issues.length > 0 && <p className="mt-1">Issues: {claim.issues.join("; ")}</p>}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section>
          <h4 className="font-medium text-ink-soft">Citation mapping</h4>
          {snapshot.citations.length === 0 ? <p className="mt-1">No citations were recorded.</p> : (
            <ul className="mt-1 space-y-1">
              {snapshot.citations.map((citation) => (
                <li key={`${citation.display}-${citation.chunk_id}`}>[{citation.display}] → evidence {citation.evidence_n ?? "n/a"} · chunk <code>{citation.chunk_id}</code></li>
              ))}
            </ul>
          )}
        </section>

        <EvidenceList title="Cited evidence" evidence={citedEvidence} citationFor={citationFor} />
        <EvidenceList title="Other retrieved evidence" evidence={otherEvidence} citationFor={citationFor} />
      </div>
    </details>
  );
}

function EvidenceList({
  title,
  evidence,
  citationFor,
}: {
  title: string;
  evidence: EvalSnapshot["evidence"];
  citationFor: (chunkId: string) => EvalSnapshot["citations"];
}) {
  return (
    <section>
      <h4 className="font-medium text-ink-soft">{title}</h4>
      {evidence.length === 0 ? <p className="mt-1">None.</p> : (
        <ul className="mt-1 space-y-2">
          {evidence.map((e) => {
            const citations = citationFor(e.chunk_id);
            return (
              <li key={e.chunk_id} className="rounded border border-line p-2">
                <p className="text-ink">Evidence {e.n} · {e.document}{e.section ? ` > ${e.section}` : ""}{e.page != null ? ` · page ${e.page}` : ""}</p>
                <p>Chunk <code>{e.chunk_id}</code></p>
                {citations.length > 0 && <p>Cited as {citations.map((c) => `[${c.display}]`).join(", ")}</p>}
                {citations.some((c) => c.highlights.length > 0) && (
                  <p>Highlights: {citations.flatMap((c) => c.highlights).join("; ")}</p>
                )}
                <p className="mt-1 whitespace-pre-wrap text-ink-soft">{e.text}</p>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

function judgeHint(g: NonNullable<EvalMetrics["end_to_end"]>["groundedness"]): string {
  if (!g.judge) return g.judge_note;
  const j = g.judge;
  const base = `Checked ${j.evaluated} of ${j.delivered_answers} answers`;
  return j.errors > 0 ? `${base}; ${j.errors} could not be checked and are not counted. Continue to run them.` : base;
}

function ReciprocalChip({ v }: { v: number | null | undefined }) {
  if (v === undefined) return <span className="text-ink-faint">–</span>;
  return <Badge tone={v === 1 ? "ok" : v && v > 0 ? "warn" : "bad"}>{v === null ? "n/a" : `rank ${v > 0 ? Math.round(1 / v) : "none"}`}</Badge>;
}

function Metric({ label, value, hint }: { label: string; value: string; hint?: string }): ReactNode {
  return (
    <div className="border-b border-line px-4 py-3.5 sm:border-b-0">
      <dt className="text-sm text-ink-soft">{label}</dt>
      <dd className="mt-0.5 text-2xl font-semibold tabular-nums">{value}</dd>
      {hint && <p className="mt-0.5 text-xs text-ink-faint">{hint}</p>}
    </div>
  );
}
