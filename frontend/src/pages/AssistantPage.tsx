import { X } from "lucide-react";
import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Button, ErrorState, Field, InlineError, Notice, PageHeader, Panel, Spinner, Toggle } from "../components/ui";
import { useSaveSettings, useSettings } from "../hooks/queries";
import type { AssistantSettings, RetrievalConfig } from "../types/api";

function validate(s: AssistantSettings): Record<string, string> {
  const e: Record<string, string> = {};
  if (!s.assistant_name.trim()) e.assistant_name = "Enter a name for the assistant.";
  if (!s.business_name.trim()) e.business_name = "Enter your business name.";
  if (!s.welcome_message.trim()) e.welcome_message = "Enter a welcome message.";
  if (!s.escalation_message.trim()) e.escalation_message = "Enter the message customers see when you escalate.";
  if (!s.no_answer_message.trim()) e.no_answer_message = "Enter the message customers see when there's no answer.";
  if (s.language.trim().length < 2) e.language = "Enter a language, such as English.";
  const r = s.retrieval;
  if (r.similarity_threshold < 0 || r.similarity_threshold > 1) e.similarity_threshold = "Use a value between 0 and 1.";
  if (r.final_context_size < 1 || r.final_context_size > 20) e.final_context_size = "Use 1 to 20.";
  if (r.vector_candidates < 1 || r.vector_candidates > 200) e.vector_candidates = "Use 1 to 200.";
  if (r.keyword_candidates < 0 || r.keyword_candidates > 200) e.keyword_candidates = "Use 0 to 200.";
  if (r.max_context_tokens < 200 || r.max_context_tokens > 16000) e.max_context_tokens = "Use 200 to 16,000.";
  return e;
}

export default function AssistantPage() {
  const { data, isLoading, error, refetch } = useSettings();
  const save = useSaveSettings();
  const [form, setForm] = useState<AssistantSettings | null>(null);
  const [saved, setSaved] = useState(false);
  const [keyword, setKeyword] = useState("");

  useEffect(() => { if (data && !form) setForm(structuredClone(data)); }, [data, form]);

  if (isLoading || (data && !form)) return <Spinner />;
  if (error || !data || !form) return <ErrorState error={error} onRetry={refetch} />;

  const errors = validate(form);
  const dirty = JSON.stringify({ ...form, updated_at: undefined }) !== JSON.stringify({ ...data, updated_at: undefined });
  const set = <K extends keyof AssistantSettings>(k: K, v: AssistantSettings[K]) => { setSaved(false); setForm({ ...form, [k]: v }); };
  const setR = <K extends keyof RetrievalConfig>(k: K, v: RetrievalConfig[K]) => { setSaved(false); setForm({ ...form, retrieval: { ...form.retrieval, [k]: v } }); };
  const numberInput = (k: keyof RetrievalConfig, step = 1) => (id: string) => (
    <input id={id} type="number" step={step} className="field" value={String(form.retrieval[k])} onChange={(e) => setR(k, (e.target.value === "" ? 0 : Number(e.target.value)) as never)} />
  );
  const addKeyword = () => {
    const k = keyword.trim();
    if (k && !form.escalation_keywords.some((x) => x.toLowerCase() === k.toLowerCase()) && form.escalation_keywords.length < 50) set("escalation_keywords", [...form.escalation_keywords, k]);
    setKeyword("");
  };

  const submit = () => {
    if (Object.keys(errors).length) return;
    save.mutate(form, { onSuccess: (d) => { setForm(structuredClone(d)); setSaved(true); } });
  };

  const text = (k: "assistant_name" | "business_name" | "language", label: string, hint?: string) => (
    <Field label={label} hint={errors[k] ?? hint}>{(id) => <input id={id} className={`field ${errors[k] ? "border-bad" : ""}`} value={form[k]} maxLength={120} onChange={(e) => set(k, e.target.value)} aria-invalid={!!errors[k]} />}</Field>
  );
  const area = (k: "business_description" | "system_instructions" | "welcome_message" | "escalation_message" | "no_answer_message", label: string, rows: number, hint?: string) => (
    <Field label={label} hint={errors[k] ?? hint}>{(id) => <textarea id={id} rows={rows} className={`field ${errors[k] ? "border-bad" : ""}`} value={form[k]} onChange={(e) => set(k, e.target.value)} aria-invalid={!!errors[k]} />}</Field>
  );

  return (
    <>
      <PageHeader title="Assistant" description="How your assistant introduces itself, what it says when it can't help, and how it searches your documents." />
      <form className="max-w-3xl space-y-8 pb-24" onSubmit={(e) => { e.preventDefault(); submit(); }}>
        <Section title="Identity" description="Shown to customers in the chat header and used to ground the assistant.">
          <div className="grid gap-4 sm:grid-cols-2">
            {text("assistant_name", "Assistant name")}
            {text("business_name", "Business name")}
          </div>
          {area("business_description", "Business description", 3, "A sentence or two about what you sell. The assistant uses it for context.")}
          {text("language", "Reply language", "The assistant writes its answers in this language.")}
        </Section>

        <Section title="Instructions" description="Extra guidance for tone and policy. These can't override the safety rules: the assistant still answers only from your documents and cites them.">
          {area("system_instructions", "Custom instructions", 5, "For example: Keep answers under four sentences. Address customers by first name if they give it.")}
        </Section>

        <Section title="Messages">
          {area("welcome_message", "Welcome message", 2)}
          {area("no_answer_message", "When there's no answer in your documents", 2, "The assistant sends this instead of guessing, and offers to bring in a person.")}
          {area("escalation_message", "When a conversation moves to your team", 2)}
        </Section>

        <Section title="Escalation rules" description="Conversations also move to your team when a customer asks for a person or raises a sensitive issue such as fraud, legal threats or safety.">
          <Field label="Extra trigger phrases" hint="If a customer's message contains one of these, it goes straight to your team.">
            {(id) => (
              <div>
                <div className="flex gap-2">
                  <input id={id} className="field" value={keyword} maxLength={60} placeholder="e.g. wholesale pricing" onChange={(e) => setKeyword(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); addKeyword(); } }} />
                  <Button type="button" onClick={addKeyword} disabled={!keyword.trim()}>Add</Button>
                </div>
                {form.escalation_keywords.length > 0 && (
                  <ul className="mt-2 flex flex-wrap gap-1.5">
                    {form.escalation_keywords.map((k) => (
                      <li key={k} className="inline-flex items-center gap-1 rounded-full bg-ink/[0.06] py-0.5 pl-2.5 pr-1 text-sm">
                        {k}
                        <button type="button" aria-label={`Remove ${k}`} onClick={() => set("escalation_keywords", form.escalation_keywords.filter((x) => x !== k))} className="rounded-full p-0.5 text-ink-faint hover:bg-ink/10 hover:text-ink"><X className="h-3.5 w-3.5" /></button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </Field>
          <Field label="Failed answers before escalating" hint="After this many unanswered questions in a row, the conversation goes to your team.">
            {(id) => <input id={id} type="number" min={1} max={10} className="field w-28" value={form.max_failed_attempts} onChange={(e) => set("max_failed_attempts", Math.min(10, Math.max(1, Number(e.target.value) || 1)))} />}
          </Field>
        </Section>

        <Section title="Retrieval" description="Controls how documents are searched. The defaults work for most knowledge bases; change them and use “Test retrieval” in the knowledge base to see the effect.">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Passages to use per answer" hint={errors.final_context_size ?? "How many passages the assistant reads."}>{numberInput("final_context_size")}</Field>
            <Field label="Similarity threshold" hint={errors.similarity_threshold ?? "0 to 1. Higher means stricter matching and more “I can't find that”."}>{numberInput("similarity_threshold", 0.05)}</Field>
            <Field label="Semantic candidates" hint={errors.vector_candidates ?? "Passages fetched by meaning before ranking."}>{numberInput("vector_candidates")}</Field>
            <Field label="Keyword candidates" hint={errors.keyword_candidates ?? "Passages fetched by exact words. 0 turns keyword search off."}>{numberInput("keyword_candidates")}</Field>
            <Field label="Maximum context (tokens)" hint={errors.max_context_tokens ?? "Upper limit on evidence sent to the model."}>{numberInput("max_context_tokens", 100)}</Field>
          </div>
          <Toggle checked={form.retrieval.rerank_enabled} onChange={(v) => setR("rerank_enabled", v)} label="Re-rank results" hint="Re-orders the shortlist for a closer match to the question." />
          {form.retrieval.rerank_enabled && (
            <Field label="Re-ranking method" hint="Cross-encoder is more accurate but downloads a model on first use.">
              {(id) => (
                <select id={id} className="field w-64" value={form.retrieval.reranker} onChange={(e) => setR("reranker", e.target.value as RetrievalConfig["reranker"])}>
                  <option value="bm25">Keyword (BM25, lightweight)</option>
                  <option value="cross_encoder">Cross-encoder (more accurate)</option>
                </select>
              )}
            </Field>
          )}
        </Section>

        <div className="fixed inset-x-0 bottom-0 z-30 border-t border-line bg-surface/95 px-4 py-3 backdrop-blur lg:left-[240px]">
          <div className="mx-auto flex max-w-3xl items-center justify-between gap-3 sm:px-4">
            <div className="min-h-[1.5rem] text-sm">
              {save.error ? <InlineError error={save.error} /> : saved && !dirty ? <Notice>Saved. New conversations use these settings.</Notice> : dirty ? <span className="text-ink-soft">You have unsaved changes.</span> : null}
            </div>
            <div className="flex gap-2">
              <Button type="button" disabled={!dirty} onClick={() => { setForm(structuredClone(data)); setSaved(false); }}>Discard</Button>
              <Button type="submit" variant="primary" loading={save.isPending} disabled={!dirty || Object.keys(errors).length > 0}>Save changes</Button>
            </div>
          </div>
        </div>
      </form>
    </>
  );
}

function Section({ title, description, children }: { title: string; description?: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="text-base font-semibold">{title}</h2>
      {description && <p className="mb-3 mt-1 max-w-2xl text-sm text-ink-soft">{description}</p>}
      <Panel className={`space-y-4 p-5 ${description ? "" : "mt-3"}`}>{children}</Panel>
    </section>
  );
}
