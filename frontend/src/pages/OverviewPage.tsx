import { AlertCircle, FileText, MessageSquare, TriangleAlert } from "lucide-react";
import { Link } from "react-router-dom";
import { EmptyState, ErrorState, PageHeader, Panel, Spinner } from "../components/ui";
import { useInsights, useOverview } from "../hooks/queries";
import { cx, timeAgo } from "../utils/format";

export default function OverviewPage() {
  const { data, isLoading, error, refetch } = useOverview();
  const insights = useInsights(30);
  if (isLoading) return <Spinner />;
  if (error || !data) return <ErrorState error={error} onRetry={refetch} />;
  const { conversations: c, documents: d, escalations: e } = data;

  const stats = [
    { label: "Conversations", value: c.total, to: "/admin/conversations" },
    { label: "Open", value: c.open, to: "/admin/conversations?status=open" },
    { label: "Escalated", value: c.escalated, to: "/admin/conversations?status=escalated", warn: c.escalated > 0 },
    { label: "Resolved", value: c.resolved, to: "/admin/conversations?status=resolved" },
    { label: "Documents indexed", value: d.indexed, to: "/admin/knowledge-base" },
  ];

  const attention = [
    e.pending + e.in_review > 0 && { icon: TriangleAlert, text: `${e.pending + e.in_review} escalation${e.pending + e.in_review === 1 ? "" : "s"} waiting for a person`, sub: e.pending ? `${e.pending} not yet opened` : "All opened, none resolved", to: "/admin/conversations?status=escalated" },
    c.with_unanswered_questions > 0 && { icon: AlertCircle, text: `${c.with_unanswered_questions} conversation${c.with_unanswered_questions === 1 ? "" : "s"} with questions the assistant couldn't answer`, sub: "These point to gaps in your documents", to: "/admin/conversations?unanswered=true" },
    d.failed > 0 && { icon: FileText, text: `${d.failed} document${d.failed === 1 ? "" : "s"} failed to index`, sub: "Open the knowledge base to see why", to: "/admin/knowledge-base?status=failed" },
  ].filter(Boolean) as { icon: typeof AlertCircle; text: string; sub: string; to: string }[];

  return (
    <>
      <PageHeader title="Overview" description="Live numbers from your conversations and knowledge base." />

      <Panel className="mb-6">
        <dl className="grid grid-cols-2 divide-line sm:grid-cols-5 sm:divide-x">
          {stats.map((s) => (
            <Link key={s.label} to={s.to} className="block border-b border-line px-5 py-4 hover:bg-paper sm:border-b-0 first:rounded-l-lg last:rounded-r-lg">
              <dt className="text-sm text-ink-soft">{s.label}</dt>
              <dd className={cx("mt-1 text-3xl font-semibold tabular-nums", s.warn && "text-flag")}>{s.value}</dd>
            </Link>
          ))}
        </dl>
      </Panel>

      <div className="mb-6 grid gap-6 lg:grid-cols-2">
        <section>
          <h2 className="mb-1 text-base font-semibold">Content gaps</h2>
          <p className="mb-2 text-xs text-ink-faint">Questions from the last 30 days that your documents could not fully answer, most asked first. Add or update a document to close a gap.</p>
          <Panel>
            {!insights.data ? <Spinner /> : insights.data.content_gaps.length === 0 ? (
              <EmptyState title="No gaps found">Every question in the last 30 days was answered from your documents.</EmptyState>
            ) : (
              <ul className="divide-y divide-line">
                {insights.data.content_gaps.map((g) => (
                  <li key={g.question}>
                    <Link to={`/admin/conversations/${g.conversation_id}`} className="flex items-start justify-between gap-3 px-4 py-3 hover:bg-paper">
                      <span className="min-w-0">
                        <span className="block truncate text-sm font-medium">{g.question}</span>
                        <span className="block text-xs text-ink-faint">{g.kind === "partial" ? "Partly answered" : "Not answered"}: {g.reason} · last asked {timeAgo(g.last_seen)}</span>
                      </span>
                      <span className="shrink-0 rounded-full bg-paper px-2 py-0.5 text-xs font-medium tabular-nums" title={`${g.conversations} conversation${g.conversations === 1 ? "" : "s"}`}>
                        {g.count}×
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </Panel>
        </section>

        <section>
          <h2 className="mb-1 text-base font-semibold">Answers rated not helpful</h2>
          <p className="mb-2 text-xs text-ink-faint">
            {insights.data ? `${insights.data.feedback.up} helpful · ${insights.data.feedback.down} not helpful in the last 30 days.` : "Customer ratings from the last 30 days."}
          </p>
          <Panel>
            {!insights.data ? <Spinner /> : insights.data.downvoted_answers.length === 0 ? (
              <EmptyState title="Nothing rated down">Customers can rate cited answers with a thumbs up or down in the chat.</EmptyState>
            ) : (
              <ul className="divide-y divide-line">
                {insights.data.downvoted_answers.map((a) => (
                  <li key={a.message_id}>
                    <Link to={`/admin/conversations/${a.conversation_id}`} className="block px-4 py-3 hover:bg-paper">
                      <span className="block truncate text-sm font-medium">{a.question ?? "Question not found"}</span>
                      <span className="block truncate text-xs text-ink-faint">{a.answer}</span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </Panel>
        </section>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <section>
          <h2 className="mb-2 text-base font-semibold">Needs attention</h2>
          <Panel>
            {attention.length === 0 ? (
              <EmptyState title="Nothing needs attention">No pending escalations, unanswered questions or failed documents.</EmptyState>
            ) : (
              <ul className="divide-y divide-line">
                {attention.map((a) => (
                  <li key={a.text}>
                    <Link to={a.to} className="flex items-start gap-3 px-4 py-3.5 hover:bg-paper">
                      <a.icon className="mt-0.5 h-4 w-4 shrink-0 text-flag" aria-hidden />
                      <span>
                        <span className="block text-sm font-medium">{a.text}</span>
                        <span className="block text-xs text-ink-faint">{a.sub}</span>
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </Panel>
        </section>

        <section>
          <h2 className="mb-2 text-base font-semibold">Recent activity</h2>
          <Panel>
            {data.recent_activity.length === 0 ? (
              <EmptyState icon={<MessageSquare className="h-7 w-7" aria-hidden />} title="No activity yet">
                Upload a document, then open the customer chat to try a question.
              </EmptyState>
            ) : (
              <ul className="divide-y divide-line">
                {data.recent_activity.map((a, i) => (
                  <li key={`${a.type}-${a.id}-${i}`}>
                    <Link to={a.type === "document" ? "/admin/knowledge-base" : `/admin/conversations/${a.id}`} className="flex items-center justify-between gap-3 px-4 py-3 hover:bg-paper">
                      <span className="min-w-0 truncate text-sm">{a.text}</span>
                      <span className="shrink-0 text-xs text-ink-faint">{timeAgo(a.at)}</span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </Panel>
        </section>
      </div>
      <p className="mt-6 text-xs text-ink-faint">{data.messages_total} messages stored across all conversations.</p>
    </>
  );
}
