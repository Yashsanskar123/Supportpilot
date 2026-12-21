import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import type { FormEvent } from "react";
import { Button, Field, InlineError, Notice, PageHeader, Panel } from "../components/ui";
import { useAuth } from "../hooks/auth";
import { api } from "../services/api";
import { passwordProblem } from "../utils/password";

interface ChangeResult {
  access_token: string;
  email: string;
}

export function PasswordForm({ forced = false }: { forced?: boolean }) {
  const { email, replaceToken } = useAuth();
  const qc = useQueryClient();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [show, setShow] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saving, setSaving] = useState(false);
  const [done, setDone] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setDone(false);
    const problem = passwordProblem(next, email ?? "") ?? (next !== again ? "The two new passwords do not match." : next === current ? "Choose a password you are not using now." : null);
    if (problem) return setError(new Error(problem));
    setSaving(true);
    try {
      const res = await api.post<ChangeResult>("/api/auth/change-password", { current_password: current, new_password: next });
      replaceToken(res.access_token); // other devices are signed out; this one stays signed in
      setCurrent("");
      setNext("");
      setAgain("");
      setDone(true);
      await qc.invalidateQueries({ queryKey: ["me"] });
    } catch (err) {
      setError(err);
    } finally {
      setSaving(false);
    }
  };

  const type = show ? "text" : "password";
  return (
    <form onSubmit={submit} className="space-y-4" noValidate>
      {/* Lets password managers attach the new password to the right account. */}
      <input type="text" name="username" autoComplete="username" value={email ?? ""} readOnly hidden />
      <Field label={forced ? "Temporary password" : "Current password"} hint={forced ? "The one you were given to sign in." : undefined}>
        {(id) => <input id={id} type={type} autoComplete="current-password" required maxLength={200} className="field" value={current} onChange={(e) => setCurrent(e.target.value)} />}
      </Field>
      <Field label="New password" hint="At least 10 characters. A few unrelated words make a strong password that is easy to remember.">
        {(id) => <input id={id} type={type} autoComplete="new-password" required maxLength={200} className="field" value={next} onChange={(e) => setNext(e.target.value)} />}
      </Field>
      <Field label="Repeat new password">
        {(id) => <input id={id} type={type} autoComplete="new-password" required maxLength={200} className="field" value={again} onChange={(e) => setAgain(e.target.value)} />}
      </Field>
      <label className="flex items-center gap-2 text-sm text-ink-soft">
        <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} /> Show passwords
      </label>
      <InlineError error={error} />
      {done && <Notice>Password changed. Any other devices that were signed in have been signed out.</Notice>}
      <Button type="submit" variant="primary" loading={saving}>{forced ? "Set password and continue" : "Change password"}</Button>
    </form>
  );
}

export default function AccountPage() {
  const { email } = useAuth();
  return (
    <div>
      <PageHeader title="Account" description={`Signed in as ${email ?? "you"}.`} />
      <Panel className="max-w-lg p-5">
        <h2 className="mb-1 text-base font-semibold">Change password</h2>
        <p className="mb-4 text-sm text-ink-soft">Changing your password signs you out on every other device.</p>
        <PasswordForm />
      </Panel>
    </div>
  );
}

/** Shown instead of the dashboard to someone whose password was set by another admin. */
export function ForcedPasswordChange() {
  return (
    <div className="mx-auto mt-10 max-w-md">
      <h1 className="text-2xl font-semibold">Choose your own password</h1>
      <p className="mt-1 mb-5 text-sm text-ink-soft">Your password was set by another admin. Choose a new one that only you know before you continue.</p>
      <Panel className="p-5"><PasswordForm forced /></Panel>
    </div>
  );
}
