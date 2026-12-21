import { ChevronDown, LifeBuoy, MessageSquare, Search, UserRound } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { AnswerText, SourceList } from "../components/Citations";
import { Badge, Button, Dialog, EmptyState, ErrorState, Field, InlineError, Panel, Spinner, StatusBadge } from "../components/ui";
import { useAgentReply, useConversation, useConversations, useResolveConversation, useStartReview } from "../hooks/queries";
import type { Citation, ConversationDetail, ConversationSummary, Message } from "../types/api";
import { ESCALATION_REASONS, cx, formatDateTime, ms, num, timeAgo } from "../utils/format";

const STATUS_FILTERS = [
  { value: "", label: "All" },
  { value: "open", label: "Open" },
  { value: "escalated", label: "Escalated" },
  { value: "resolved", label: "Resolved" },
  { value: "closed", label: "Closed" },
];

export default function ConversationsPage() {
  const { id } = useParams();
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState("");
  const status = params.get("status") ?? "";
  const unanswered = params.get("unanswered") === "true";
  const list = useConversations({ q: q.trim(), status, unanswered });

  const setFilter = (next: { status?: string; unanswered?: boolean }) => {
    const p: Record<string, string> = {};
    const s = next.status ?? status;
    const u = next.unanswered ?? unanswered;
    if (s) p.status = s;
    if (u) p.unanswered = "true";
    setParams(p);
  };

  return (
    <div className="lg:grid lg:grid-cols-[360px_1fr] lg:gap-6">
      <section className={cx(id && "hidden lg:block")}>
        <h1 className="mb-4 text-2xl font-semibold">Conversations</h1>
        <div className="relative mb-3">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-ink-faint" aria-hidden />
          <label htmlFor="conv-search" className="sr-only">Search conversations</label>
          <input id="conv-search" className="field pl-9" placeholder="Search messages" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <div className="mb-3 flex flex-wrap gap-1" role="group" aria-label="Filter by status">
          {STATUS_FILTERS.map((f) => (
            <button key={f.value || "all"} aria-pressed={status === f.value} onClick={() => setFilter({ status: f.value })} className={cx("rounded-full px-3 py-1 text-sm", status === f.value ? "bg-ink text-white" : "text-ink-soft hover:bg-ink/5")}>
              {f.label}
            </button>
          ))}
        </div>
        <label className="mb-3 flex items-center gap-2 text-sm text-ink-soft">
          <input type="checkbox" checked={unanswered} onChange={(e) => setFilter({ unanswered: e.target.checked })} className="h-4 w-4 rounded border-line-strong accent-[#1F5F8B]" />
          Only with unanswered questions
        </label>

        <Panel className="overflow-hidden">
          {list.isLoading ? <Spinner /> : list.error ? <ErrorState error={list.error} onRetry={list.refetch} /> : list.data!.items.length === 0 ? (
            <EmptyState icon={<MessageSquare className="h-7 w-7" aria-hidden />} title={q || status || unanswered ? "No conversations match" : "No conversations yet"}>
              {q || status || unanswered ? "Try clearing a filter." : "Conversations appear here once customers start chatting."}
            </EmptyState>
          ) : (
            <ul className="divide-y divide-line">
              {list.data!.items.map((c) => <ConversationRow key={c.id} c={c} active={c.id === id} />)}
            </ul>
          )}
        </Panel>
        {list.data && list.data.total > list.data.items.length && <p className="mt-2 text-xs text-ink-faint">Showing {list.data.items.length} of {list.data.total}. Narrow the search to see others.</p>}
      </section>

      <section className={cx("min-w-0", !id && "hidden lg:block")}>
        {id ? <ConversationDetailView id={id} /> : (
          <Panel className="mt-12 hidden lg:block"><EmptyState title="Select a conversation">Choose one on the left to read it, see its sources, and reply.</EmptyState></Panel>
        )}
      </section>
    </div>
  );
}

function ConversationRow({ c, active }: { c: ConversationSummary; active: boolean }) {
  return (
    <li>
      <Link to={`/admin/conversations/${c.id}${location.search}`} aria-current={active ? "true" : undefined} className={cx("block px-4 py-3 hover:bg-paper", active && "bg-harbor-tint/60")}>
        <div className="flex items-start justify-between gap-2">
          <p className="truncate text-sm font-medium">{c.title ?? "Untitled conversation"}</p>
          <span className="shrink-0 text-xs text-ink-faint">{timeAgo(c.updated_at)}</span>
        </div>
        <div className="mt-1.5 flex items-center gap-2">
          <StatusBadge status={c.status} />
          {c.has_unanswered && <Badge tone="warn">Unanswered</Badge>}
          {c.customer_id && <span className="truncate text-xs text-ink-faint">{c.customer_id}</span>}
        </div>
      </Link>
    </li>
  );
}

function ConversationDetailView({ id }: { id: string }) {
  const navigate = useNavigate();
  const { data, isLoading, error, refetch } = useConversation(id);
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => { endRef.current?.scrollIntoView({ block: "nearest" }); }, [data?.messages.length]);

  if (isLoading) return <Spinner />;
  if (error || !data) return <ErrorState error={error} onRetry={refetch} />;

  return (
    <div className="mt-0 lg:mt-12">
      <button onClick={() => navigate(`/admin/conversations${location.search}`)} className="mb-3 text-sm text-harbor lg:hidden">← All conversations</button>
      <Panel>
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-5 py-4">
          <div className="min-w-0">
            <h2 className="truncate text-lg font-semibold">{data.title ?? "Untitled conversation"}</h2>
            <p className="mt-1 text-sm text-ink-faint">
              Started {formatDateTime(data.created_at)}{data.customer_id ? ` · Customer ${data.customer_id}` : " · No customer ID"}
            </p>
          </div>
          <StatusBadge status={data.status} />
        </header>

        <EscalationBanner conv={data} />

        <ol className="max-h-[52vh] space-y-4 overflow-y-auto px-5 py-5">
          {data.messages.map((m) => <TranscriptMessage key={m.id} m={m} />)}
          <div ref={endRef} />
        </ol>

        <ReplyBox conv={data} />
      </Panel>
    </div>
  );
}

function EscalationBanner({ conv }: { conv: ConversationDetail }) {
  const open = conv.escalations.find((e) => e.status !== "resolved");
  const latest = open ?? conv.escalations[conv.escalations.length - 1];
  const review = useStartReview(conv.id);
  const [resolving, setResolving] = useState(false);
  if (!latest) return null;
  return (
    <div className={cx("border-b px-5 py-3.5 text-sm", open ? "border-flag-line bg-flag-tint" : "border-line bg-paper")}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <LifeBuoy className={cx("h-4 w-4", open ? "text-flag" : "text-ink-faint")} aria-hidden />
        <span className="font-medium">{ESCALATION_REASONS[latest.reason_code] ?? latest.reason_code}</span>
        <StatusBadge status={latest.status} />
        <span className="text-xs text-ink-faint">Escalated {timeAgo(latest.created_at)}</span>
        {open && (
          <span className="ml-auto flex gap-2">
            {open.status === "pending" && <Button className="h-8" onClick={() => review.mutate(open.id)} loading={review.isPending}>Start review</Button>}
            <Button variant="primary" className="h-8" onClick={() => setResolving(true)}>Mark resolved</Button>
          </span>
        )}
      </div>
      {latest.reason_detail && <p className="mt-1.5 text-ink-soft">{latest.reason_detail}</p>}
      {latest.resolution_note && <p className="mt-1.5 text-ink-soft">Resolution note: {latest.resolution_note}</p>}
      <InlineError error={review.error} />
      <ResolveDialog conv={conv} open={resolving} onClose={() => setResolving(false)} />
    </div>
  );
}

function ResolveDialog({ conv, open, onClose }: { conv: ConversationDetail; open: boolean; onClose: () => void }) {
  const resolve = useResolveConversation(conv.id);
  const [note, setNote] = useState("");
  return (
    <Dialog open={open} onClose={onClose} title="Mark as resolved">
      <p className="mb-4 text-sm text-ink-soft">The conversation moves to Resolved. If the customer writes again, it reopens.</p>
      <Field label="Resolution note (optional)" hint="Visible to your team only.">
        {(fid) => <textarea id={fid} rows={3} maxLength={2000} className="field" value={note} onChange={(e) => setNote(e.target.value)} />}
      </Field>
      <div className="mt-3"><InlineError error={resolve.error} /></div>
      <div className="mt-5 flex justify-end gap-2">
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="primary" loading={resolve.isPending} onClick={() => resolve.mutate(note.trim(), { onSuccess: () => { setNote(""); onClose(); } })}>Mark resolved</Button>
      </div>
    </Dialog>
  );
}

function ReplyBox({ conv }: { conv: ConversationDetail }) {
  const reply = useAgentReply(conv.id);
  const [text, setText] = useState("");
  if (conv.status === "closed") return <p className="border-t border-line px-5 py-3 text-sm text-ink-faint">This conversation was closed by the customer. Replies are disabled.</p>;
  const submit = () => {
    const t = text.trim();
    if (t) reply.mutate(t, { onSuccess: () => setText("") });
  };
  return (
    <form className="border-t border-line px-5 py-4" onSubmit={(e) => { e.preventDefault(); submit(); }}>
      <label htmlFor="agent-reply" className="label">Reply as support team</label>
      <textarea
        id="agent-reply" rows={3} maxLength={4000} className="field" value={text} onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); submit(); } }}
        placeholder={conv.status === "escalated" ? "Write your reply to the customer…" : "Reply to the customer. Replies appear in their chat."}
      />
      <div className="mt-2 flex items-center justify-between gap-3">
        <p className="text-xs text-ink-faint">Customers see replies in their chat window. Press Ctrl or ⌘ + Enter to send.</p>
        <Button type="submit" variant="primary" loading={reply.isPending} disabled={!text.trim()}>Send reply</Button>
      </div>
      <div className="mt-2"><InlineError error={reply.error} /></div>
    </form>
  );
}

function TranscriptMessage({ m }: { m: Message }) {
  const [source, setSource] = useState<Citation | null>(null);
  const mine = m.role === "customer";
  const who = mine ? "Customer" : m.role === "agent" ? "Support team" : "Assistant";
  return (
    <li className={cx("flex", mine ? "justify-end" : "justify-start")}>
      <div className="max-w-[92%] sm:max-w-[82%]">
        <p className={cx("mb-1 flex items-center gap-1.5 text-xs font-medium text-ink-faint", mine && "justify-end")}>
          {m.role === "agent" && <UserRound className="h-3 w-3" aria-hidden />}
          {who} · <span className="font-normal">{formatDateTime(m.created_at)}</span>
        </p>
        <div className={cx("rounded-lg px-3.5 py-2.5 text-[15px] leading-relaxed", mine ? "bg-harbor text-white" : m.role === "agent" ? "border border-flag-line bg-flag-tint" : "border border-line bg-surface")}>
          {m.role === "assistant" ? <AnswerText text={m.content} citations={m.citations} onOpen={setSource} /> : <p className="whitespace-pre-wrap">{m.content}</p>}
          {m.role === "assistant" && <SourceList citations={m.citations} onOpen={setSource} active={source?.chunk_id} />}
          {source && (
            <blockquote className="mt-2 border-l-2 border-harbor bg-paper px-3 py-2 text-sm text-ink-soft">
              <span className="font-medium text-ink">{source.document_name}</span>: {source.snippet}
            </blockquote>
          )}
        </div>
        {m.role === "assistant" && m.feedback && (
          <p className="mt-1 text-xs"><Badge tone={m.feedback === "down" ? "warn" : "ok"}>{m.feedback === "down" ? "Customer: not helpful" : "Customer: helpful"}</Badge></p>
        )}
        {m.role === "assistant" && m.meta && <HowAnswered meta={m.meta} />}
      </div>
    </li>
  );
}

function HowAnswered({ meta }: { meta: NonNullable<Message["meta"]> }) {
  const [open, setOpen] = useState(false);
  const chunks = meta.retrieval?.chunks ?? [];
  return (
    <div className="mt-1.5 text-xs">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className="inline-flex items-center gap-1 text-ink-faint hover:text-ink">
        <ChevronDown className={cx("h-3.5 w-3.5 transition-transform", open && "rotate-180")} aria-hidden /> How this was answered
      </button>
      {open && (
        <div className="mt-2 space-y-2.5 rounded border border-line bg-paper p-3 text-ink-soft">
          <p><span className="font-medium text-ink">Handled as:</span> {meta.response_type?.replace("_", " ")}{meta.intent ? ` (classified as ${meta.intent.replace("_", " ")})` : ""}{meta.intent_reason ? `. ${meta.intent_reason}` : ""}</p>
          {meta.retrieval?.standalone_query && <p><span className="font-medium text-ink">Search query:</span> {meta.retrieval.standalone_query}</p>}
          {chunks.length > 0 && (
            <div>
              <p className="mb-1 font-medium text-ink">Passages retrieved</p>
              <ol className="list-inside list-decimal space-y-0.5">
                {chunks.map((c, i) => <li key={i}>{c.document_name}{c.page_number ? `, p. ${c.page_number}` : ""} <span className="text-ink-faint">(similarity {num(c.vector_similarity)}, keyword match {Math.round(c.keyword_coverage * 100)}%)</span></li>)}
              </ol>
            </div>
          )}
          {meta.validation && (
            <p><span className="font-medium text-ink">Validation:</span> {meta.validation.passed ? "passed" : "failed"}{meta.validation.issues.length ? `. ${meta.validation.issues.join(" ")}` : ""}</p>
          )}
          <p className="text-ink-faint">
            {meta.latency_ms !== undefined && <>Took {ms(meta.latency_ms)}. </>}
            {meta.token_usage ? `${meta.token_usage.prompt_tokens + meta.token_usage.completion_tokens} tokens (provider-reported). ` : "Token usage not reported. "}
            {meta.llm && <>Model: {meta.llm.provider}/{meta.llm.model}. </>}
          </p>
          {meta.confidence_indicators?.note && <p className="text-ink-faint">{String(meta.confidence_indicators.note)}</p>}
        </div>
      )}
    </div>
  );
}
