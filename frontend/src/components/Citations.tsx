import { FileText } from "lucide-react";
import { Fragment, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { api } from "../services/api";
import type { Citation } from "../types/api";
import { cx } from "../utils/format";
import { Dialog, Spinner } from "./ui";

/**
 * Answers are plain text with canonical "[n]" markers. Messages saved by earlier versions may still hold
 * Markdown around a marker (**[1]**), which would otherwise print as literal asterisks.
 */
export function cleanAnswer(text: string): string {
  return text
    .replace(/\*\*\s*(\[\d{1,3}\])\s*\*\*/g, "$1")
    .replace(/\[\s*\*\*\s*(\d{1,3})\s*\*\*\s*\]/g, "[$1]")
    .replace(/\*\*(.+?)\*\*/g, "$1");
}

/** Turns "[1]" markers in an answer into buttons that open the supporting source. */
export function AnswerText({ text, citations, onOpen }: { text: string; citations: Citation[]; onOpen: (c: Citation) => void }) {
  const byIndex = new Map(citations.map((c) => [c.index, c]));
  const parts: ReactNode[] = [];
  cleanAnswer(text).split(/(\[\d{1,3}\])/g).forEach((piece, i) => {
    const m = piece.match(/^\[(\d{1,3})\]$/);
    const cite = m ? byIndex.get(Number(m[1])) : undefined;
    if (m && !cite) return; // a marker with no real source behind it is never shown
    if (cite) {
      parts.push(
        <button
          key={i}
          type="button"
          onClick={() => onOpen(cite)}
          title={`${cite.document_name}${cite.page_number ? `, page ${cite.page_number}` : ""}`}
          aria-label={`Open source ${cite.index}: ${cite.document_name}`}
          className="mx-0.5 inline-flex h-[18px] min-w-[18px] -translate-y-px items-center justify-center rounded bg-harbor-tint px-1 text-[11px] font-semibold leading-none text-harbor-dark hover:bg-harbor hover:text-white"
        >
          {cite.index}
        </button>,
      );
    } else parts.push(<Fragment key={i}>{piece}</Fragment>);
  });
  return <p className="whitespace-pre-wrap">{parts}</p>;
}

export function sourceLabel(c: Citation): string {
  return [c.document_name, c.page_number ? `p. ${c.page_number}` : null, c.section].filter(Boolean).join(" · ");
}

/** The list of documents behind an answer, shown under the message. */
export function SourceList({ citations, onOpen, active }: { citations: Citation[]; onOpen: (c: Citation) => void; active?: string | null }) {
  if (!citations.length) return null;
  return (
    <ul className="mt-3 space-y-1.5 border-t border-line pt-3">
      {citations.map((c) => (
        <li key={c.chunk_id}>
          <button
            type="button"
            onClick={() => onOpen(c)}
            className={cx("flex w-full items-start gap-2 rounded px-2 py-1.5 text-left text-sm hover:bg-paper", active === c.chunk_id && "bg-paper")}
          >
            <span className="mt-0.5 inline-flex h-[18px] min-w-[18px] items-center justify-center rounded bg-harbor-tint px-1 text-[11px] font-semibold text-harbor-dark">{c.index}</span>
            <span className="min-w-0">
              <span className="flex items-center gap-1.5 font-medium text-ink">
                <FileText className="h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden />
                <span className="truncate">{c.document_name}</span>
              </span>
              <span className="block truncate text-xs text-ink-faint">{[c.page_number ? `Page ${c.page_number}` : null, c.section].filter(Boolean).join(" · ") || "Document"}</span>
              {c.highlights?.[0] && <span className="mt-0.5 line-clamp-2 block text-xs italic text-ink-soft">“{c.highlights[0]}”</span>}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

interface Preview {
  document_name: string;
  page_number: number | null;
  section: string | null;
  text: string;
}

/** The passage with the supporting sentence(s) marked. Highlights are exact substrings written by the server. */
export function HighlightedText({ text, highlights }: { text: string; highlights: string[] }) {
  const ranges = highlights
    .map((h) => ({ start: text.indexOf(h), len: h.length }))
    .filter((r) => r.start >= 0 && r.len > 0)
    .sort((a, b) => a.start - b.start);
  const out: ReactNode[] = [];
  let cursor = 0;
  ranges.forEach((r, i) => {
    if (r.start < cursor) return; // overlapping highlights: the earlier one already covers it
    if (r.start > cursor) out.push(<Fragment key={`t${i}`}>{text.slice(cursor, r.start)}</Fragment>);
    out.push(
      <mark key={`m${i}`} className="rounded-sm bg-harbor-tint px-0.5 font-medium text-ink">
        {text.slice(r.start, r.start + r.len)}
      </mark>,
    );
    cursor = r.start + r.len;
  });
  out.push(<Fragment key="rest">{text.slice(cursor)}</Fragment>);
  return <p className="whitespace-pre-wrap">{out}</p>;
}

/** Full cited passage with the supporting sentence marked. Falls back to the stored excerpt if the source was removed. */
export function SourceDialog({ citation, conversationId, onClose }: { citation: Citation | null; conversationId: string; onClose: () => void }) {
  const [preview, setPreview] = useState<Preview | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "gone">("idle");

  useEffect(() => {
    if (!citation) return;
    let cancelled = false;
    setPreview(null);
    setState("loading");
    api
      .get<Preview>(`/api/chat/conversations/${conversationId}/citations/${citation.chunk_id}`, false)
      .then((p) => !cancelled && (setPreview(p), setState("idle")))
      .catch(() => !cancelled && setState("gone"));
    return () => {
      cancelled = true;
    };
  }, [citation, conversationId]);

  return (
    <Dialog open={!!citation} onClose={onClose} title={citation ? `Source ${citation.index}` : "Source"} wide>
      {citation && (
        <div>
          <p className="font-medium">{citation.document_name}</p>
          <p className="text-sm text-ink-faint">{[citation.page_number ? `Page ${citation.page_number}` : null, citation.section].filter(Boolean).join(" · ") || "Whole document"}</p>
          {!!citation.highlights?.length && <p className="mt-3 text-xs text-ink-faint">The part that supports the answer is highlighted.</p>}
          <div className="mt-3 border-l-2 border-harbor bg-paper px-4 py-3 text-sm leading-relaxed">
            {state === "loading" && <Spinner label="Loading passage" />}
            {state === "gone" && (
              <>
                <p className="mb-2 text-xs text-flag">The original document is no longer available. Showing the excerpt saved with this answer.</p>
                <p className="whitespace-pre-wrap">{citation.highlights?.length ? citation.highlights.join(" … ") : citation.snippet}</p>
              </>
            )}
            {preview && <HighlightedText text={preview.text} highlights={citation.highlights ?? []} />}
          </div>
        </div>
      )}
    </Dialog>
  );
}
