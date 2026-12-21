import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, ArrowUp, LifeBuoy, Plus, RotateCw, ThumbsDown, ThumbsUp } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AnswerText, SourceDialog, SourceList } from "../components/Citations";
import { Spinner } from "../components/ui";
import { ApiError, api } from "../services/api";
import type { ChatResponse, Citation, Message, PublicConfig, PublicConversation } from "../types/api";
import { cx } from "../utils/format";

const CONV_KEY = "sp_conversation_id";
const MAX_LEN = 2000;
const store = {
  get: () => {
    try {
      return localStorage.getItem(CONV_KEY);
    } catch {
      return null;
    }
  },
  set: (v: string) => {
    try {
      localStorage.setItem(CONV_KEY, v);
    } catch {
      /* not persisted */
    }
  },
  clear: () => {
    try {
      localStorage.removeItem(CONV_KEY);
    } catch {
      /* ignore */
    }
  },
};

export default function ChatPage() {
  const qc = useQueryClient();
  const config = useQuery({ queryKey: ["public-config"], queryFn: () => api.get<PublicConfig>("/api/chat/config", false) });
  const [conversationId, setConversationId] = useState<string | null>(store.get());
  const [pending, setPending] = useState<Message | null>(null); // customer message awaiting a reply
  const [failed, setFailed] = useState<{ text: string; error: string } | null>(null);
  const [draft, setDraft] = useState("");
  const [openCitation, setOpenCitation] = useState<Citation | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const conversation = useQuery({
    queryKey: ["chat", conversationId],
    queryFn: () => api.get<PublicConversation>(`/api/chat/conversations/${conversationId}`, false),
    enabled: !!conversationId,
    retry: (count, err) => !(err instanceof ApiError && err.status === 404) && count < 2,
    // While a human owns the conversation, poll for their replies.
    refetchInterval: (q) => (q.state.data?.status === "escalated" ? 5000 : false),
  });

  useEffect(() => {
    if (conversation.error instanceof ApiError && conversation.error.status === 404) {
      store.clear();
      setConversationId(null);
    }
  }, [conversation.error]);

  const send = useMutation({
    mutationFn: async (text: string) => {
      let id = conversationId;
      if (!id) {
        const created = await api.post<PublicConversation>("/api/chat/conversations", {}, false);
        id = created.id;
        store.set(id);
        setConversationId(id);
      }
      return api.post<ChatResponse>(`/api/chat/conversations/${id}/messages`, { content: text }, false);
    },
    onSuccess: (res) => {
      setPending(null);
      setFailed(null);
      qc.invalidateQueries({ queryKey: ["chat", res.conversation_id] });
    },
    onError: (err, text) => {
      setPending(null);
      setFailed({ text, error: err instanceof Error ? err.message : "Message not sent." });
      // The customer's message may have been saved even though the assistant failed to reply.
      if (conversationId) qc.invalidateQueries({ queryKey: ["chat", conversationId] });
    },
  });

  const submit = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || send.isPending) return;
      setFailed(null);
      setPending({ id: "pending", role: "customer", content: trimmed, citations: [], created_at: new Date().toISOString() });
      setDraft("");
      send.mutate(trimmed);
    },
    [send],
  );

  const messages = conversation.data?.messages ?? [];
  const status = conversation.data?.status;
  const escalated = status === "escalated";
  const locked = status === "closed";

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, pending, failed]);

  const reset = () => {
    store.clear();
    setConversationId(null);
    setPending(null);
    setFailed(null);
    qc.removeQueries({ queryKey: ["chat"] });
  };

  if (config.isLoading) return <div className="min-h-screen bg-paper"><Spinner /></div>;
  const cfg = config.data;
  const name = cfg?.assistant_name ?? "Support";

  return (
    <div className="mx-auto flex h-[100dvh] max-w-3xl flex-col bg-surface sm:border-x sm:border-line">
      <header className="flex items-center justify-between border-b border-line px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="grid h-9 w-9 place-items-center rounded-lg bg-harbor text-sm font-semibold text-white" aria-hidden>
            {name.charAt(0).toUpperCase()}
          </div>
          <div>
            <h1 className="text-[15px] font-semibold leading-tight">{name}</h1>
            <p className="text-xs text-ink-faint">{cfg?.business_name ?? "Customer support"}</p>
          </div>
        </div>
        <div className="flex items-center gap-1">
          <button onClick={reset} className="inline-flex h-8 items-center gap-1.5 rounded px-2.5 text-sm text-ink-soft hover:bg-ink/5">
            <Plus className="h-4 w-4" aria-hidden /> New chat
          </button>
          <Link to="/login" className="rounded px-2.5 py-1.5 text-sm text-ink-faint hover:bg-ink/5">Staff</Link>
        </div>
      </header>

      {escalated && (
        <div role="status" className="flex items-start gap-2.5 border-b border-flag-line bg-flag-tint px-4 py-2.5 text-sm text-flag sm:px-6">
          <LifeBuoy className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <p>
            <span className="font-medium">A person from our team will reply here.</span> You can keep adding details below. Replies appear in this conversation.
          </p>
        </div>
      )}

      <main className="flex-1 overflow-y-auto px-4 py-5 sm:px-6" aria-live="polite">
        {conversation.isLoading && conversationId ? (
          <Spinner label="Loading conversation" />
        ) : (
          <ol className="space-y-5">
            <Bubble role="assistant" name={name}>
              <p className="whitespace-pre-wrap">{cfg?.welcome_message ?? "How can I help?"}</p>
            </Bubble>
            {messages.map((m) => (
              <MessageItem key={m.id} m={m} assistantName={name} onOpen={setOpenCitation} conversationId={conversationId} />
            ))}
            {pending && <Bubble role="customer"><p className="whitespace-pre-wrap">{pending.content}</p></Bubble>}
            {send.isPending && (
              <Bubble role="assistant" name={name}>
                <span className="inline-flex gap-1 py-1" role="status" aria-label={`${name} is typing`}>
                  {[0, 1, 2].map((i) => (
                    <span key={i} className="sp-dot h-1.5 w-1.5 rounded-full bg-ink-faint" style={{ animationDelay: `${i * 0.18}s` }} />
                  ))}
                </span>
              </Bubble>
            )}
            {failed && (
              <li role="alert" className="flex items-start gap-3 rounded border border-bad/25 bg-bad-tint p-3 text-sm">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-bad" aria-hidden />
                <div className="flex-1">
                  <p className="font-medium text-bad">Your message didn't get an answer</p>
                  <p className="mt-0.5 text-ink-soft">{failed.error}</p>
                </div>
                <button onClick={() => submit(failed.text)} className="inline-flex items-center gap-1.5 rounded border border-line-strong bg-surface px-2.5 py-1 text-sm hover:bg-paper">
                  <RotateCw className="h-3.5 w-3.5" aria-hidden /> Retry
                </button>
              </li>
            )}
          </ol>
        )}
        <div ref={endRef} />
      </main>

      <footer className="border-t border-line px-4 py-3 sm:px-6">
        {locked ? (
          <p className="py-2 text-center text-sm text-ink-soft">
            This conversation is closed. <button onClick={reset} className="font-medium text-harbor underline">Start a new chat</button>
          </p>
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              submit(draft);
            }}
            className="flex items-end gap-2"
          >
            <div className="flex-1">
              <label htmlFor="msg" className="sr-only">Message</label>
              <textarea
                id="msg"
                rows={1}
                value={draft}
                maxLength={MAX_LEN}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submit(draft);
                  }
                }}
                placeholder={escalated ? "Add more details for our team…" : "Ask a question…"}
                className="field max-h-40 min-h-[40px] resize-none"
                style={{ fieldSizing: "content" } as React.CSSProperties}
              />
              {draft.length > MAX_LEN - 200 && <p className="hint text-right">{draft.length}/{MAX_LEN}</p>}
            </div>
            <button
              type="submit"
              disabled={!draft.trim() || send.isPending}
              aria-label="Send message"
              className={cx("grid h-10 w-10 shrink-0 place-items-center rounded bg-harbor text-white transition-colors hover:bg-harbor-dark", "disabled:cursor-not-allowed disabled:bg-line-strong")}
            >
              <ArrowUp className="h-5 w-5" aria-hidden />
            </button>
          </form>
        )}
        <p className="mt-2 text-center text-xs text-ink-faint">Answers come from {cfg?.business_name ?? "our"} documents. Check the sources before you rely on them.</p>
      </footer>

      {conversationId && <SourceDialog citation={openCitation} conversationId={conversationId} onClose={() => setOpenCitation(null)} />}
    </div>
  );
}

function Bubble({ role, name, children }: { role: "assistant" | "customer" | "agent"; name?: string; children: React.ReactNode }) {
  const mine = role === "customer";
  return (
    <li className={cx("flex", mine ? "justify-end" : "justify-start")}>
      <div className={cx("max-w-[88%] sm:max-w-[80%]", mine && "text-right")}>
        {!mine && <p className="mb-1 text-xs font-medium text-ink-faint">{role === "agent" ? "Support team" : name}</p>}
        <div
          className={cx(
            "inline-block rounded-lg px-3.5 py-2.5 text-left text-[15px] leading-relaxed",
            mine && "bg-harbor text-white",
            role === "assistant" && "border border-line bg-surface",
            role === "agent" && "border border-flag-line bg-flag-tint text-ink",
          )}
        >
          {children}
        </div>
      </div>
    </li>
  );
}

function RateAnswer({ m, conversationId }: { m: Message; conversationId: string }) {
  const qc = useQueryClient();
  const key = ["chat", conversationId];
  const rate = useMutation({
    mutationFn: (value: "up" | "down" | null) =>
      api.put<Message>(`/api/chat/conversations/${conversationId}/messages/${m.id}/feedback`, { value }, false),
    onMutate: async (value) => {
      // Show the choice at once; undo it if the request fails.
      await qc.cancelQueries({ queryKey: key });
      const before = qc.getQueryData<PublicConversation>(key);
      if (before) qc.setQueryData<PublicConversation>(key, { ...before, messages: before.messages.map((x) => (x.id === m.id ? { ...x, feedback: value } : x)) });
      return { before };
    },
    onError: (_e, _v, ctx) => ctx?.before && qc.setQueryData(key, ctx.before),
  });
  const choose = (v: "up" | "down") => rate.mutate(m.feedback === v ? null : v);
  const btn = (v: "up" | "down", label: string, Icon: typeof ThumbsUp) => (
    <button
      type="button"
      onClick={() => choose(v)}
      aria-pressed={m.feedback === v}
      aria-label={label}
      title={label}
      className={cx("rounded p-1 text-ink-faint hover:bg-paper hover:text-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-harbor", m.feedback === v && "bg-paper text-harbor")}
    >
      <Icon className="h-4 w-4" aria-hidden />
    </button>
  );
  return (
    <div className="mt-2 flex items-center gap-1 border-t border-line pt-2">
      <span className="mr-1 text-xs text-ink-faint">Was this helpful?</span>
      {btn("up", "Helpful", ThumbsUp)}
      {btn("down", "Not helpful", ThumbsDown)}
      {m.feedback && <span className="ml-1 text-xs text-ink-faint" role="status">Thanks for the feedback</span>}
    </div>
  );
}

function MessageItem({ m, assistantName, onOpen, conversationId }: { m: Message; assistantName: string; onOpen: (c: Citation) => void; conversationId: string | null }) {
  if (m.role === "customer") return <Bubble role="customer"><p className="whitespace-pre-wrap">{m.content}</p></Bubble>;
  if (m.role === "agent") return <Bubble role="agent"><p className="whitespace-pre-wrap">{m.content}</p></Bubble>;
  return (
    <Bubble role="assistant" name={assistantName}>
      <AnswerText text={m.content} citations={m.citations} onOpen={onOpen} />
      <SourceList citations={m.citations} onOpen={onOpen} />
      {conversationId && m.citations.length > 0 && <RateAnswer m={m} conversationId={conversationId} />}
    </Bubble>
  );
}
