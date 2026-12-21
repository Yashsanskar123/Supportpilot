const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";
const TOKEN_KEY = "sp_admin_token";

// localStorage can throw (private mode, blocked storage): every access is guarded.
export const tokenStore = {
  get(): string | null {
    try {
      return localStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },
  set(token: string) {
    try {
      localStorage.setItem(TOKEN_KEY, token);
    } catch {
      /* in-memory only */
    }
  },
  clear() {
    try {
      localStorage.removeItem(TOKEN_KEY);
    } catch {
      /* ignore */
    }
  },
};

export class ApiError extends Error {
  status: number;
  code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export const AUTH_EXPIRED_EVENT = "sp:auth-expired";

interface Options {
  method?: string;
  body?: unknown;
  form?: FormData;
  admin?: boolean;
}

function messageFrom(data: unknown, fallback: string): { code: string; message: string } {
  const d = data as { error?: { code?: string; message?: string }; detail?: unknown } | null;
  if (d?.error?.message) return { code: d.error.code ?? "error", message: d.error.message };
  if (Array.isArray(d?.detail)) {
    const first = d.detail[0] as { loc?: string[]; msg?: string } | undefined;
    const field = first?.loc?.filter((p) => p !== "body").join(".");
    return { code: "validation_failed", message: first ? `${field ? field + ": " : ""}${first.msg}` : fallback };
  }
  if (typeof d?.detail === "string") return { code: "error", message: d.detail };
  return { code: "error", message: fallback };
}

export async function request<T>(path: string, opts: Options = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (opts.admin) {
    const token = tokenStore.get();
    if (token) headers.Authorization = `Bearer ${token}`;
  }
  let body: BodyInit | undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.body);
  }

  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, { method: opts.method ?? "GET", headers, body });
  } catch {
    throw new ApiError(0, "network", "Can't reach the server. Check that the backend is running.");
  }
  if (res.status === 204) return undefined as T;

  let data: unknown = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON body */
  }
  if (!res.ok) {
    if (res.status === 401 && opts.admin) {
      tokenStore.clear();
      window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
    }
    const { code, message } = messageFrom(data, `Request failed (${res.status})`);
    throw new ApiError(res.status, code, message);
  }
  return data as T;
}

export const api = {
  get: <T>(path: string, admin = true) => request<T>(path, { admin }),
  post: <T>(path: string, body?: unknown, admin = true) => request<T>(path, { method: "POST", body: body ?? {}, admin }),
  put: <T>(path: string, body: unknown, admin = true) => request<T>(path, { method: "PUT", body, admin }),
  del: <T>(path: string) => request<T>(path, { method: "DELETE", admin: true }),
  upload: <T>(path: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<T>(path, { method: "POST", form, admin: true });
  },
};
