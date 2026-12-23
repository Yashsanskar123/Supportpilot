import type { EvalCaseResult, EvalMetrics, EvalRunSummary } from "../types/api";

export type Unit = "rate" | "count" | "ms";
export type Verdict = "better" | "worse" | "same" | "n/a";

export interface MetricRow {
  label: string;
  unit: Unit;
  a: number | null;
  b: number | null;
  /** true: a higher value is an improvement; false: a lower value is; null: just a change, neither good nor bad. */
  higherIsBetter: boolean | null;
}

const num = (v: number | null | undefined): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** The headline numbers of two runs, side by side. `a` is the earlier run, `b` the one being looked at. */
export function metricRows(a: EvalMetrics, b: EvalMetrics): MetricRow[] {
  const row = (label: string, unit: Unit, higherIsBetter: boolean | null, pick: (m: EvalMetrics) => number | null | undefined): MetricRow => ({
    label, unit, higherIsBetter, a: num(pick(a)), b: num(pick(b)),
  });
  const tokens = (m: EvalMetrics) => (m.end_to_end?.tokens ? m.end_to_end.tokens.prompt + m.end_to_end.tokens.completion : null);
  return [
    row("Questions passed", "rate", true, (m) => m.end_to_end?.overall_pass_rate),
    row("Answered when it should", "rate", true, (m) => m.end_to_end?.answer_rate_on_answerable),
    row("Key facts present", "rate", true, (m) => m.end_to_end?.fact_coverage),
    row("Unsupported claims avoided", "rate", true, (m) => m.end_to_end?.hallucination_resistance?.rate),
    row("Missing information stated", "rate", true, (m) => m.end_to_end?.gap_acknowledgement_rate),
    row("Declined correctly", "rate", true, (m) => m.end_to_end?.correct_abstention_rate),
    row("Escalated correctly", "rate", true, (m) => m.end_to_end?.correct_escalation_rate),
    row("Needless escalations", "rate", false, (m) => m.end_to_end?.unnecessary_escalation_rate),
    row("Citation precision", "rate", true, (m) => m.end_to_end?.citation_precision),
    row("Citation hit rate", "rate", true, (m) => m.end_to_end?.citation_hit_rate),
    row("Forbidden content", "count", false, (m) => m.end_to_end?.forbidden_content_violations),
    row("Errors", "count", false, (m) => m.end_to_end?.errors),
    row("Recall@k", "rate", true, (m) => m.retrieval.recall_at_k),
    row("Precision@k", "rate", true, (m) => m.retrieval.precision_at_k),
    row("Mean reciprocal rank", "count", true, (m) => m.retrieval.mrr),
    row("Section recall@k", "rate", true, (m) => m.retrieval.section_recall_at_k),
    row("Section precision@k", "rate", true, (m) => m.retrieval.section_precision_at_k),
    row("Response time (median)", "ms", false, (m) => m.end_to_end?.latency_ms.p50),
    row("Tokens used", "count", null, tokens),
  ];
}

/** Differences smaller than this are rounding noise, not a change. */
const EPSILON: Record<Unit, number> = { rate: 0.0005, count: 0.0005, ms: 50 };

export function verdict(r: MetricRow): Verdict {
  if (r.a === null || r.b === null) return "n/a";
  const diff = r.b - r.a;
  if (Math.abs(diff) < EPSILON[r.unit]) return "same";
  if (r.higherIsBetter === null) return "same"; // changed, but neither good nor bad: shown without a verdict colour
  return diff > 0 === r.higherIsBetter ? "better" : "worse";
}

export type CaseStatus = "passed" | "failed" | "not_run" | "missing";

export function caseStatus(r: EvalCaseResult | undefined): CaseStatus {
  if (!r) return "missing";
  if (r.error?.startsWith("Not run")) return "not_run";
  return r.passed ? "passed" : "failed";
}

export interface CaseChange {
  id: string;
  question: string;
  from: CaseStatus;
  to: CaseStatus;
}

/** Questions whose outcome differs between the two runs. Only comparable when both runs scored the questions. */
export function caseChanges(a: EvalCaseResult[], b: EvalCaseResult[]): { fixed: CaseChange[]; broke: CaseChange[] } {
  const before = new Map(a.map((r) => [r.id, r]));
  const fixed: CaseChange[] = [];
  const broke: CaseChange[] = [];
  for (const r of b) {
    const from = caseStatus(before.get(r.id));
    const to = caseStatus(r);
    // A question that did not run in either run says nothing about quality, so it is not a "fix" or a "break".
    if (from === "missing" || from === "not_run" || to === "not_run") continue;
    if (from === "failed" && to === "passed") fixed.push({ id: r.id, question: r.question, from, to });
    if (from === "passed" && to === "failed") broke.push({ id: r.id, question: r.question, from, to });
  }
  return { fixed, broke };
}

/** Reasons the two runs may not be a fair comparison. Empty when they are. */
export function comparabilityWarnings(a: EvalRunSummary, b: EvalRunSummary): string[] {
  const out: string[] = [];
  if (a.dataset !== b.dataset) out.push(`They used different datasets (${a.dataset} and ${b.dataset}), so the questions differ.`);
  if ((a.config.with_generation === false) !== (b.config.with_generation === false)) out.push("One run included generated answers and the other was retrieval only.");
  if (a.config.fact_match !== b.config.fact_match) out.push("The key-fact check was tightened between these runs (whole words and numbers only), so key-fact scores are not directly comparable.");
  if (a.error || b.error) out.push("One of the runs is incomplete, so its scores cover only the questions that ran.");
  const total = b.metrics?.cases.total ?? 0;
  if (total > 0 && total < 30) out.push(`With ${total} questions, one question is worth about ${Math.round(100 / total)} points, and the model's wording varies from run to run. Treat small changes as noise.`);
  return out;
}

export function formatValue(v: number | null, unit: Unit): string {
  if (v === null) return "n/a";
  if (unit === "rate") return `${(v * 100).toFixed(0)}%`;
  if (unit === "ms") return v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`;
  return Number.isInteger(v) ? v.toLocaleString("en-US") : v.toFixed(2);
}

export function formatChange(r: MetricRow): string {
  if (r.a === null || r.b === null) return "";
  const diff = r.b - r.a;
  if (Math.abs(diff) < EPSILON[r.unit]) return "no change";
  const sign = diff > 0 ? "+" : "−";
  const abs = Math.abs(diff);
  if (r.unit === "rate") return `${sign}${(abs * 100).toFixed(0)} pts`;
  if (r.unit === "ms") return `${sign}${abs >= 1000 ? `${(abs / 1000).toFixed(1)} s` : `${Math.round(abs)} ms`}`;
  return `${sign}${Number.isInteger(abs) ? abs.toLocaleString("en-US") : abs.toFixed(2)}`;
}
