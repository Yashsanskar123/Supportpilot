import { FileText, RefreshCw, Search, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import type { DragEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { Badge, Button, ConfirmDialog, Dialog, EmptyState, ErrorState, InlineError, PageHeader, Panel, Spinner, StatusBadge } from "../components/ui";
import { useDeleteDocument, useDocument, useDocumentChunks, useDocuments, useKbSearch, useReindex, useUploadDocument } from "../hooks/queries";
import type { DocumentItem } from "../types/api";
import { cx, formatBytes, formatDateTime, num, timeAgo } from "../utils/format";

const ACCEPT = ".pdf,.docx,.txt,.md,.markdown";
const STATUSES = ["", "indexed", "processing", "uploaded", "failed"];

export default function KnowledgeBasePage() {
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState("");
  const status = params.get("status") ?? "";
  const docs = useDocuments(q.trim(), status);
  const upload = useUploadDocument();
  const [uploadErrors, setUploadErrors] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const [detailId, setDetailId] = useState<string | null>(null);
  const [toDelete, setToDelete] = useState<DocumentItem | null>(null);
  const del = useDeleteDocument();
  const fileInput = useRef<HTMLInputElement>(null);

  const handleFiles = async (files: FileList | File[]) => {
    setUploadErrors([]);
    const errors: string[] = [];
    for (const file of Array.from(files)) {
      try {
        await upload.mutateAsync(file);
      } catch (err) {
        errors.push(`${file.name}: ${err instanceof Error ? err.message : "upload failed"}`);
      }
    }
    setUploadErrors(errors);
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files.length) void handleFiles(e.dataTransfer.files);
  };

  return (
    <>
      <PageHeader
        title="Knowledge base"
        description="The assistant answers only from these documents. Supported: PDF, DOCX, TXT and Markdown, up to 15 MB each."
        actions={
          <>
            <input ref={fileInput} type="file" accept={ACCEPT} multiple hidden onChange={(e) => e.target.files && handleFiles(e.target.files)} />
            <Button variant="primary" onClick={() => fileInput.current?.click()} loading={upload.isPending}>
              <Upload className="h-4 w-4" aria-hidden /> Upload documents
            </Button>
          </>
        }
      />

      <div
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cx("mb-4 rounded-lg border border-dashed px-4 py-5 text-center text-sm transition-colors", dragging ? "border-harbor bg-harbor-tint text-harbor-dark" : "border-line-strong text-ink-faint")}
      >
        Drop files here to upload
      </div>
      {uploadErrors.length > 0 && (
        <div className="mb-4 space-y-1.5">
          {uploadErrors.map((e) => <InlineError key={e} error={new Error(e)} />)}
        </div>
      )}

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <div className="relative min-w-[200px] flex-1 sm:max-w-xs">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-ink-faint" aria-hidden />
          <label htmlFor="doc-search" className="sr-only">Search documents</label>
          <input id="doc-search" className="field pl-9" placeholder="Search by file name" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <div className="flex gap-1" role="group" aria-label="Filter by status">
          {STATUSES.map((s) => (
            <button
              key={s || "all"}
              onClick={() => setParams(s ? { status: s } : {})}
              aria-pressed={status === s}
              className={cx("rounded-full px-3 py-1 text-sm", status === s ? "bg-ink text-white" : "text-ink-soft hover:bg-ink/5")}
            >
              {s ? s.charAt(0).toUpperCase() + s.slice(1) : "All"}
            </button>
          ))}
        </div>
      </div>

      <Panel className="overflow-hidden">
        {docs.isLoading ? (
          <Spinner />
        ) : docs.error ? (
          <ErrorState error={docs.error} onRetry={docs.refetch} />
        ) : docs.data!.length === 0 ? (
          q || status ? (
            <EmptyState title="No documents match" action={<Button onClick={() => { setQ(""); setParams({}); }}>Clear filters</Button>}>Try a different name or status.</EmptyState>
          ) : (
            <EmptyState icon={<FileText className="h-7 w-7" aria-hidden />} title="No documents yet" action={<Button variant="primary" onClick={() => fileInput.current?.click()}>Upload your first document</Button>}>
              Add a returns policy, FAQ or product guide. The assistant will cite them in its answers.
            </EmptyState>
          )
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead>
                <tr className="border-b border-line text-left text-ink-soft">
                  <th className="px-4 py-2.5 font-medium">Document</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 text-right font-medium">Chunks</th>
                  <th className="px-4 py-2.5 font-medium">Uploaded</th>
                  <th className="w-24 px-4 py-2.5"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {docs.data!.map((d) => (
                  <tr key={d.id} className="hover:bg-paper">
                    <td className="px-4 py-3">
                      <button onClick={() => setDetailId(d.id)} className="text-left">
                        <span className="block font-medium text-ink hover:text-harbor">{d.filename}</span>
                        <span className="block text-xs text-ink-faint">{d.file_type.toUpperCase()} · {formatBytes(d.size_bytes)}{d.page_count ? ` · ${d.page_count} pages` : ""}</span>
                      </button>
                      {d.status === "failed" && d.error_message && <p className="mt-1 max-w-md text-xs text-bad">{d.error_message}</p>}
                    </td>
                    <td className="px-4 py-3"><StatusBadge status={d.status} /></td>
                    <td className="px-4 py-3 text-right tabular-nums">{d.status === "indexed" ? d.chunk_count : "–"}</td>
                    <td className="px-4 py-3 text-ink-soft" title={formatDateTime(d.uploaded_at)}>{timeAgo(d.uploaded_at)}</td>
                    <td className="px-4 py-3 text-right">
                      <button onClick={() => setToDelete(d)} aria-label={`Delete ${d.filename}`} className="rounded p-1.5 text-ink-faint hover:bg-bad-tint hover:text-bad">
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <RetrievalTester />

      <DocumentDetailDialog id={detailId} onClose={() => setDetailId(null)} />
      <ConfirmDialog
        open={!!toDelete}
        title="Delete document?"
        confirmLabel="Delete document"
        loading={del.isPending}
        onClose={() => setToDelete(null)}
        onConfirm={() => toDelete && del.mutate(toDelete.id, { onSuccess: () => setToDelete(null) })}
        body={<>
          <p><strong className="text-ink">{toDelete?.filename}</strong> and its {toDelete?.chunk_count ?? 0} indexed chunks will be removed. The assistant will stop using it immediately.</p>
          <p className="mt-2">Earlier answers keep their saved source excerpts.</p>
          <div className="mt-3"><InlineError error={del.error} /></div>
        </>}
      />
    </>
  );
}

function DocumentDetailDialog({ id, onClose }: { id: string | null; onClose: () => void }) {
  const doc = useDocument(id);
  const chunks = useDocumentChunks(doc.data?.status === "indexed" ? id : null);
  const reindex = useReindex();
  const d = doc.data;
  return (
    <Dialog open={!!id} onClose={onClose} title={d?.filename ?? "Document"} wide>
      {doc.isLoading ? <Spinner /> : doc.error ? <ErrorState error={doc.error} /> : d && (
        <div className="space-y-6">
          <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-4">
            <Meta label="Status"><StatusBadge status={d.status} /></Meta>
            <Meta label="Chunks">{d.chunk_count}</Meta>
            <Meta label="Embedding model">{d.embedding_model ?? "n/a"}</Meta>
            <Meta label="Indexed">{d.indexed_at ? formatDateTime(d.indexed_at) : "n/a"}</Meta>
          </dl>
          {d.error_message && <InlineError error={new Error(d.error_message)} />}

          <section>
            <div className="mb-2 flex items-center justify-between">
              <h3 className="font-semibold">Ingestion log</h3>
              <Button onClick={() => reindex.mutate(d.id)} loading={reindex.isPending} className="h-8"><RefreshCw className="h-3.5 w-3.5" aria-hidden /> Re-index</Button>
            </div>
            <ol className="divide-y divide-line rounded border border-line text-sm">
              {d.ingestion_log.length === 0 && <li className="px-3 py-2 text-ink-faint">No log entries yet.</li>}
              {d.ingestion_log.map((e, i) => (
                <li key={i} className="flex gap-3 px-3 py-2">
                  <span className="w-16 shrink-0 text-xs text-ink-faint">{new Date(e.at).toLocaleTimeString()}</span>
                  <Badge tone={e.step === "error" ? "bad" : e.step === "warning" ? "warn" : "neutral"} className="h-fit shrink-0">{e.step}</Badge>
                  <span className="text-ink-soft">{e.message}</span>
                </li>
              ))}
            </ol>
            <InlineError error={reindex.error} />
          </section>

          {d.status === "indexed" && (
            <section>
              <h3 className="mb-2 font-semibold">Indexed chunks</h3>
              {chunks.isLoading ? <Spinner /> : chunks.error ? <ErrorState error={chunks.error} /> : (
                <ul className="max-h-72 space-y-2 overflow-y-auto">
                  {chunks.data!.map((c) => (
                    <li key={c.id} className="rounded border border-line p-3 text-sm">
                      <p className="mb-1 text-xs text-ink-faint">#{c.chunk_index + 1} · {c.token_count} tokens{c.page_number ? ` · page ${c.page_number}` : ""}{c.section ? ` · ${c.section}` : ""}</p>
                      <p className="whitespace-pre-wrap text-ink-soft">{c.text.length > 400 ? c.text.slice(0, 400) + "…" : c.text}</p>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}
        </div>
      )}
    </Dialog>
  );
}

function Meta({ label, children }: { label: string; children: React.ReactNode }) {
  return <div><dt className="text-xs text-ink-faint">{label}</dt><dd className="mt-0.5 font-medium">{children}</dd></div>;
}

function RetrievalTester() {
  const [query, setQuery] = useState("");
  const search = useKbSearch();
  const r = search.data;
  return (
    <section className="mt-10">
      <h2 className="text-base font-semibold">Test retrieval</h2>
      <p className="mb-3 mt-1 max-w-2xl text-sm text-ink-soft">See which passages the assistant would use for a question, with their scores. This doesn't call the language model.</p>
      <form className="mb-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); if (query.trim()) search.mutate(query.trim()); }}>
        <label htmlFor="kb-q" className="sr-only">Question</label>
        <input id="kb-q" className="field max-w-xl" placeholder="e.g. How long do refunds take?" value={query} maxLength={500} onChange={(e) => setQuery(e.target.value)} />
        <Button type="submit" loading={search.isPending}>Search</Button>
      </form>
      <InlineError error={search.error} />
      {r && (
        <Panel>
          {r.results.length === 0 ? (
            <EmptyState title="No relevant passages found">The assistant would say it can't answer this. Add a document that covers it, or lower the similarity threshold in Assistant settings.</EmptyState>
          ) : (
            <ol className="divide-y divide-line">
              {r.results.map((c) => (
                <li key={c.chunk_id} className="px-4 py-3 text-sm">
                  <div className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-1">
                    <span className="font-medium">{c.final_rank}. {c.document_name}</span>
                    <span className="text-xs text-ink-faint">{[c.page_number ? `page ${c.page_number}` : null, c.section].filter(Boolean).join(" · ")}</span>
                    <span className="ml-auto text-xs text-ink-faint">similarity {num(c.vector_similarity)} · keyword match {Math.round(c.keyword_coverage * 100)}% · fused {c.rrf_score.toFixed(4)}</span>
                  </div>
                  <p className="text-ink-soft">{c.text.length > 320 ? c.text.slice(0, 320) + "…" : c.text}</p>
                </li>
              ))}
            </ol>
          )}
          <details className="border-t border-line px-4 py-2.5 text-xs text-ink-faint">
            <summary className="cursor-pointer">Retrieval details</summary>
            <pre className="mt-2 overflow-x-auto whitespace-pre-wrap">{JSON.stringify(r.diagnostics, null, 2)}</pre>
          </details>
        </Panel>
      )}
    </section>
  );
}
