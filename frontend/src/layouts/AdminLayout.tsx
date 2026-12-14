import { BookOpen, ExternalLink, FlaskConical, LayoutDashboard, LogOut, Menu, MessageSquare, SlidersHorizontal, X } from "lucide-react";
import { useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { Badge } from "../components/ui";
import { useAuth } from "../hooks/auth";
import { useOverview } from "../hooks/queries";
import { cx } from "../utils/format";

const NAV = [
  { to: "/admin", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/admin/conversations", label: "Conversations", icon: MessageSquare, badge: true },
  { to: "/admin/knowledge-base", label: "Knowledge base", icon: BookOpen },
  { to: "/admin/assistant", label: "Assistant", icon: SlidersHorizontal },
  { to: "/admin/evaluation", label: "Evaluation", icon: FlaskConical },
];

export default function AdminLayout() {
  const { email, logout } = useAuth();
  const navigate = useNavigate();
  const overview = useOverview();
  const [open, setOpen] = useState(false);
  const waiting = (overview.data?.escalations.pending ?? 0) + (overview.data?.escalations.in_review ?? 0);

  const sidebar = (
    <nav className="flex h-full flex-col" aria-label="Main">
      <div className="flex items-center gap-2.5 px-5 py-5">
        <div className="grid h-8 w-8 place-items-center rounded-lg bg-harbor" aria-hidden>
          <svg viewBox="0 0 32 32" className="h-5 w-5"><path d="M9 21l5-10 3 6 2-4 4 8" fill="none" stroke="white" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </div>
        <span className="text-[17px] font-semibold tracking-tight">SupportPilot</span>
      </div>
      <ul className="flex-1 space-y-0.5 px-3">
        {NAV.map(({ to, label, icon: Icon, end, badge }) => (
          <li key={to}>
            <NavLink
              to={to}
              end={end}
              onClick={() => setOpen(false)}
              className={({ isActive }) => cx("flex items-center gap-3 rounded px-3 py-2 text-sm font-medium", isActive ? "bg-harbor-tint text-harbor-dark" : "text-ink-soft hover:bg-ink/5 hover:text-ink")}
            >
              <Icon className="h-4 w-4" aria-hidden />
              <span className="flex-1">{label}</span>
              {badge && waiting > 0 && <Badge tone="warn">{waiting}</Badge>}
            </NavLink>
          </li>
        ))}
      </ul>
      <div className="border-t border-line p-3">
        <a href="/" target="_blank" rel="noreferrer" className="flex items-center gap-3 rounded px-3 py-2 text-sm text-ink-soft hover:bg-ink/5">
          <ExternalLink className="h-4 w-4" aria-hidden /> Open customer chat
        </a>
        <div className="mt-1 flex items-center justify-between gap-2 px-3 py-2">
          <span className="truncate text-xs text-ink-faint" title={email ?? ""}>{email}</span>
          <button
            onClick={() => {
              logout();
              navigate("/login");
            }}
            aria-label="Sign out"
            title="Sign out"
            className="rounded p-1.5 text-ink-faint hover:bg-ink/5 hover:text-ink"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </nav>
  );

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[240px_1fr]">
      <aside className="sticky top-0 hidden h-screen border-r border-line bg-surface lg:block">{sidebar}</aside>

      <div className="flex items-center justify-between border-b border-line bg-surface px-4 py-3 lg:hidden">
        <span className="font-semibold">SupportPilot</span>
        <button onClick={() => setOpen(true)} aria-label="Open menu" className="rounded p-1.5 hover:bg-ink/5"><Menu className="h-5 w-5" /></button>
      </div>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-ink/40" onClick={() => setOpen(false)} />
          <div className="absolute inset-y-0 left-0 w-64 bg-surface shadow-pop">
            <button onClick={() => setOpen(false)} aria-label="Close menu" className="absolute right-3 top-4 rounded p-1.5 hover:bg-ink/5"><X className="h-4 w-4" /></button>
            {sidebar}
          </div>
        </div>
      )}

      <main className="min-w-0 px-4 py-6 sm:px-8 sm:py-8">
        <div className="mx-auto max-w-6xl"><Outlet /></div>
      </main>
    </div>
  );
}
