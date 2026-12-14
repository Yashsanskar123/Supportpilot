import { AlertTriangle, Inbox, Loader2, X } from "lucide-react";
import { useEffect, useId, useRef } from "react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { cx } from "../utils/format";

// ---------------------------------------------------------------- Button
type Variant = "primary" | "secondary" | "ghost" | "danger";
const VARIANTS: Record<Variant, string> = {
  primary: "bg-harbor text-white hover:bg-harbor-dark disabled:bg-harbor/50",
  secondary: "border border-line-strong bg-surface text-ink hover:bg-paper disabled:text-ink-faint",
  ghost: "text-ink-soft hover:bg-ink/5 disabled:text-ink-faint",
  danger: "border border-bad/30 bg-surface text-bad hover:bg-bad-tint disabled:text-ink-faint",
};

export function Button({
  variant = "secondary",
  loading,
  className,
  children,
  disabled,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; loading?: boolean }) {
  return (
    <button
      {...rest}
      disabled={disabled || loading}
      className={cx(
        "inline-flex h-9 items-center justify-center gap-2 whitespace-nowrap rounded px-3.5 text-sm font-medium transition-colors disabled:cursor-not-allowed",
        VARIANTS[variant],
        className,
      )}
    >
      {loading && <Loader2 className="sp-spin h-4 w-4" aria-hidden />}
      {children}
    </button>
  );
}

// ---------------------------------------------------------------- Badge
type Tone = "neutral" | "info" | "ok" | "warn" | "bad";
const TONES: Record<Tone, string> = {
  neutral: "bg-ink/[0.06] text-ink-soft",
  info: "bg-harbor-tint text-harbor-dark",
  ok: "bg-ok-tint text-ok",
  warn: "bg-flag-tint text-flag",
  bad: "bg-bad-tint text-bad",
};
export function Badge({ tone = "neutral", children, className }: { tone?: Tone; children: ReactNode; className?: string }) {
  return <span className={cx("inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-medium", TONES[tone], className)}>{children}</span>;
}

export function statusTone(status: string): Tone {
  switch (status) {
    case "indexed":
    case "resolved":
    case "completed":
      return "ok";
    case "failed":
      return "bad";
    case "escalated":
    case "pending":
      return "warn";
    case "processing":
    case "uploaded":
    case "in_review":
    case "running":
    case "open":
      return "info";
    default:
      return "neutral";
  }
}
const STATUS_LABEL: Record<string, string> = { in_review: "In review", uploaded: "Queued" };
export function StatusBadge({ status }: { status: string }) {
  const label = STATUS_LABEL[status] ?? status.charAt(0).toUpperCase() + status.slice(1);
  return <Badge tone={statusTone(status)}>{label}</Badge>;
}

// ---------------------------------------------------------------- States
export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 py-10 text-sm text-ink-faint justify-center">
      <Loader2 className="sp-spin h-4 w-4" aria-hidden /> {label}…
    </div>
  );
}

export function EmptyState({ title, children, action, icon }: { title: string; children?: ReactNode; action?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center px-6 py-14 text-center">
      <div className="mb-3 text-ink-faint">{icon ?? <Inbox className="h-7 w-7" aria-hidden />}</div>
      <p className="font-medium text-ink">{title}</p>
      {children && <p className="mt-1 max-w-sm text-sm text-ink-soft">{children}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const message = error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div role="alert" className="m-4 flex items-start gap-3 rounded border border-bad/25 bg-bad-tint p-4 text-sm text-bad">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="flex-1">
        <p className="font-medium">Couldn't load this</p>
        <p className="mt-0.5 text-ink-soft">{message}</p>
      </div>
      {onRetry && (
        <Button variant="secondary" onClick={onRetry} className="h-8">
          Try again
        </Button>
      )}
    </div>
  );
}

export function InlineError({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <p role="alert" className="rounded border border-bad/25 bg-bad-tint px-3 py-2 text-sm text-bad">
      {error instanceof Error ? error.message : "Something went wrong."}
    </p>
  );
}

// ---------------------------------------------------------------- Layout helpers
export function PageHeader({ title, description, actions }: { title: string; description?: string; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-2xl font-semibold">{title}</h1>
        {description && <p className="mt-1 max-w-2xl text-sm text-ink-soft">{description}</p>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Panel({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx("rounded-lg border border-line bg-surface", className)}>{children}</div>;
}

// ---------------------------------------------------------------- Dialog
export function Dialog({ open, onClose, title, children, wide }: { open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    ref.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus();
    };
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-ink/40 p-4 sm:p-10" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={ref} tabIndex={-1} role="dialog" aria-modal="true" aria-labelledby={titleId} className={cx("w-full rounded-lg bg-surface shadow-pop focus:outline-none", wide ? "max-w-3xl" : "max-w-md")}>
        <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
          <h2 id={titleId} className="text-base font-semibold">{title}</h2>
          <button onClick={onClose} aria-label="Close" className="rounded p-1 text-ink-faint hover:bg-ink/5 hover:text-ink">
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="p-5">{children}</div>
      </div>
    </div>
  );
}

export function ConfirmDialog({ open, title, body, confirmLabel, onConfirm, onClose, loading }: { open: boolean; title: string; body: ReactNode; confirmLabel: string; onConfirm: () => void; onClose: () => void; loading?: boolean }) {
  return (
    <Dialog open={open} onClose={onClose} title={title}>
      <div className="text-sm text-ink-soft">{body}</div>
      <div className="mt-5 flex justify-end gap-2">
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="danger" onClick={onConfirm} loading={loading}>{confirmLabel}</Button>
      </div>
    </Dialog>
  );
}

// ---------------------------------------------------------------- Form
export function Field({ label, hint, children }: { label: string; hint?: string; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className="label">{label}</label>
      {children(id)}
      {hint && <p className="hint">{hint}</p>}
    </div>
  );
}

export function Toggle({ checked, onChange, label, hint }: { checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string }) {
  const id = useId();
  return (
    <div className="flex items-start justify-between gap-4">
      <div>
        <label htmlFor={id} className="label mb-0">{label}</label>
        {hint && <p className="hint mt-0.5">{hint}</p>}
      </div>
      <button id={id} type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)} className={cx("relative h-6 w-10 shrink-0 rounded-full transition-colors", checked ? "bg-harbor" : "bg-line-strong")}>
        <span className={cx("absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all", checked ? "left-[18px]" : "left-0.5")} />
      </button>
    </div>
  );
}

// ---------------------------------------------------------------- Toast
export function Notice({ tone = "ok", children }: { tone?: "ok" | "bad"; children: ReactNode }) {
  return (
    <p role="status" className={cx("rounded px-3 py-2 text-sm", tone === "ok" ? "bg-ok-tint text-ok" : "bg-bad-tint text-bad")}>
      {children}
    </p>
  );
}
