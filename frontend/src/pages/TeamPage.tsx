import { Copy, KeyRound, RefreshCw, UserPlus } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
import { Badge, Button, ConfirmDialog, Dialog, EmptyState, ErrorState, Field, InlineError, Notice, PageHeader, Panel, Spinner } from "../components/ui";
import { useAddMember, useMemberAction, useTeam } from "../hooks/queries";
import type { TeamMember } from "../types/api";
import { timeAgo } from "../utils/format";
import { generatePassword, passwordProblem } from "../utils/password";

/** Shown once, right after a password is set: the admin has to pass it on, and it is never displayed again. */
function ShareCredentials({ email, password, onClose }: { email: string; password: string; onClose: () => void }) {
  const [copied, setCopied] = useState(false);
  const text = `Email: ${email}\nTemporary password: ${password}`;
  return (
    <div className="space-y-4">
      <Notice>Done. Give these details to {email}.</Notice>
      <pre className="overflow-x-auto rounded border border-line bg-paper p-3 text-sm">{text}</pre>
      <p className="text-sm text-ink-soft">They will be asked to choose their own password when they sign in. This temporary password is not shown again, so copy it now.</p>
      <div className="flex justify-end gap-2">
        <Button onClick={async () => { try { await navigator.clipboard.writeText(text); setCopied(true); } catch { /* the text is selectable above */ } }}>
          <Copy className="h-4 w-4" aria-hidden /> {copied ? "Copied" : "Copy"}
        </Button>
        <Button variant="primary" onClick={onClose}>Close</Button>
      </div>
    </div>
  );
}

function PasswordField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <Field label="Temporary password" hint="At least 10 characters. Generate one, then pass it on.">
      {(id) => (
        <div className="flex gap-2">
          <input id={id} type="text" autoComplete="off" spellCheck={false} required maxLength={200} className="field font-mono" value={value} onChange={(e) => onChange(e.target.value)} />
          <Button type="button" onClick={() => onChange(generatePassword())}><RefreshCw className="h-4 w-4" aria-hidden /> Generate</Button>
        </div>
      )}
    </Field>
  );
}

function AddDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const add = useAddMember();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [created, setCreated] = useState<{ email: string; password: string } | null>(null);

  const close = () => { setEmail(""); setPassword(""); setProblem(null); setCreated(null); add.reset(); onClose(); };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const p = passwordProblem(password, email);
    setProblem(p);
    if (p) return;
    add.mutate({ email, password }, { onSuccess: (m) => setCreated({ email: m.email, password }) });
  };

  return (
    <Dialog open={open} onClose={close} title="Add a team member">
      {created ? <ShareCredentials {...created} onClose={close} /> : (
        <form onSubmit={submit} className="space-y-4" noValidate>
          <Field label="Email">{(id) => <input id={id} type="email" autoComplete="off" required className="field" value={email} onChange={(e) => setEmail(e.target.value)} />}</Field>
          <PasswordField value={password} onChange={setPassword} />
          {problem && <InlineError error={new Error(problem)} />}
          <InlineError error={add.error} />
          <p className="text-xs text-ink-faint">Every team member has full access to the dashboard.</p>
          <div className="flex justify-end gap-2">
            <Button type="button" onClick={close}>Cancel</Button>
            <Button type="submit" variant="primary" loading={add.isPending}>Add member</Button>
          </div>
        </form>
      )}
    </Dialog>
  );
}

function ResetDialog({ member, onClose }: { member: TeamMember | null; onClose: () => void }) {
  const act = useMemberAction();
  const [password, setPassword] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [done, setDone] = useState<{ email: string; password: string } | null>(null);
  const close = () => { setPassword(""); setProblem(null); setDone(null); act.reset(); onClose(); };
  if (!member) return null;
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const p = passwordProblem(password, member.email);
    setProblem(p);
    if (p) return;
    act.mutate({ id: member.id, action: "reset-password", password }, { onSuccess: () => setDone({ email: member.email, password }) });
  };
  return (
    <Dialog open onClose={close} title={`Reset password for ${member.email}`}>
      {done ? <ShareCredentials {...done} onClose={close} /> : (
        <form onSubmit={submit} className="space-y-4" noValidate>
          <p className="text-sm text-ink-soft">They will be signed out everywhere and must choose a new password at their next sign-in.</p>
          <PasswordField value={password} onChange={setPassword} />
          {problem && <InlineError error={new Error(problem)} />}
          <InlineError error={act.error} />
          <div className="flex justify-end gap-2">
            <Button type="button" onClick={close}>Cancel</Button>
            <Button type="submit" variant="primary" loading={act.isPending}>Reset password</Button>
          </div>
        </form>
      )}
    </Dialog>
  );
}

export default function TeamPage() {
  const team = useTeam();
  const act = useMemberAction();
  const [adding, setAdding] = useState(false);
  const [resetting, setResetting] = useState<TeamMember | null>(null);
  const [deactivating, setDeactivating] = useState<TeamMember | null>(null);

  return (
    <div>
      <PageHeader
        title="Team"
        description="People who can sign in to this dashboard. Everyone here has full access."
        actions={<Button variant="primary" onClick={() => setAdding(true)}><UserPlus className="h-4 w-4" aria-hidden /> Add team member</Button>}
      />
      {team.isLoading ? <Spinner /> : team.error ? <ErrorState error={team.error} onRetry={() => team.refetch()} /> : team.data!.length === 0 ? (
        <EmptyState title="No team members">Add the first one.</EmptyState>
      ) : (
        <Panel className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">Team members</caption>
            <thead>
              <tr className="border-b border-line text-left text-xs text-ink-faint">
                <th scope="col" className="px-4 py-2.5 font-medium">Email</th>
                <th scope="col" className="px-4 py-2.5 font-medium">Status</th>
                <th scope="col" className="px-4 py-2.5 font-medium">Last sign-in</th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {team.data!.map((m) => (
                <tr key={m.id}>
                  <th scope="row" className="px-4 py-3 text-left font-normal">
                    {m.email} {m.is_you && <Badge tone="info">You</Badge>}
                  </th>
                  <td className="px-4 py-3">
                    {!m.is_active ? <Badge tone="bad">Deactivated</Badge> : m.must_change_password ? <Badge tone="warn">Has not set a password yet</Badge> : <Badge tone="ok">Active</Badge>}
                  </td>
                  <td className="px-4 py-3 text-ink-soft">{m.last_login_at ? timeAgo(m.last_login_at) : "Never"}</td>
                  <td className="px-4 py-3">
                    <div className="flex justify-end gap-2">
                      {m.is_you ? <span className="text-xs text-ink-faint">Change your password under Account</span> : (
                        <>
                          <Button className="h-8" onClick={() => setResetting(m)}><KeyRound className="h-3.5 w-3.5" aria-hidden /> Reset password</Button>
                          {m.is_active ? (
                            <Button className="h-8" variant="danger" onClick={() => setDeactivating(m)}>Deactivate</Button>
                          ) : (
                            <Button className="h-8" onClick={() => act.mutate({ id: m.id, action: "reactivate" })} loading={act.isPending && act.variables?.id === m.id}>Reactivate</Button>
                          )}
                        </>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
      {act.error && !deactivating && !resetting && <div className="mt-3"><InlineError error={act.error} /></div>}

      <AddDialog open={adding} onClose={() => setAdding(false)} />
      <ResetDialog member={resetting} onClose={() => setResetting(null)} />
      <ConfirmDialog
        open={!!deactivating}
        title="Deactivate this person?"
        body={<>{deactivating?.email} will be signed out immediately and will not be able to sign in. You can reactivate them later.{act.error && <span className="mt-3 block"><InlineError error={act.error} /></span>}</>}
        confirmLabel="Deactivate"
        loading={act.isPending}
        onClose={() => { setDeactivating(null); act.reset(); }}
        onConfirm={() => deactivating && act.mutate({ id: deactivating.id, action: "deactivate" }, { onSuccess: () => setDeactivating(null) })}
      />
    </div>
  );
}
