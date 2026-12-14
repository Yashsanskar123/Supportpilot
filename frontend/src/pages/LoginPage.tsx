import { useState } from "react";
import type { FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { Button, Field, InlineError } from "../components/ui";
import { useAuth } from "../hooks/auth";

export default function LoginPage() {
  const { token, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: string } | null)?.from ?? "/admin";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  if (token) return <Navigate to={from} replace />;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email.trim(), password);
      navigate(from, { replace: true });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid min-h-screen place-items-center px-4">
      <div className="w-full max-w-sm">
        <div className="mb-6 flex items-center gap-2.5">
          <div className="grid h-9 w-9 place-items-center rounded-lg bg-harbor" aria-hidden>
            <svg viewBox="0 0 32 32" className="h-5 w-5"><path d="M9 21l5-10 3 6 2-4 4 8" fill="none" stroke="white" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
          </div>
          <span className="text-xl font-semibold tracking-tight">SupportPilot</span>
        </div>
        <form onSubmit={submit} className="space-y-4 rounded-lg border border-line bg-surface p-6">
          <h1 className="text-lg font-semibold">Sign in to the dashboard</h1>
          <Field label="Email">{(id) => <input id={id} type="email" autoComplete="username" required className="field" value={email} onChange={(e) => setEmail(e.target.value)} />}</Field>
          <Field label="Password">{(id) => <input id={id} type="password" autoComplete="current-password" required maxLength={72} className="field" value={password} onChange={(e) => setPassword(e.target.value)} />}</Field>
          <InlineError error={error} />
          <Button type="submit" variant="primary" loading={busy} className="w-full">Sign in</Button>
        </form>
        <p className="mt-4 text-center text-sm text-ink-faint">Looking for help? <Link to="/" className="font-medium text-harbor">Chat with support</Link></p>
      </div>
    </div>
  );
}
