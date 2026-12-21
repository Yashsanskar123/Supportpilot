import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { AUTH_EXPIRED_EVENT, api, tokenStore } from "../services/api";

interface AuthValue {
  token: string | null;
  email: string | null;
  login: (email: string, password: string) => Promise<void>;
  /** Ends this session on the server (the token stops working), then clears it here. */
  logout: () => Promise<void>;
  /** After a password change the server issues a fresh token; this keeps the person signed in. */
  replaceToken: (token: string) => void;
}

const AuthContext = createContext<AuthValue | null>(null);
const EMAIL_KEY = "sp_admin_email";

function readEmail(): string | null {
  try {
    return localStorage.getItem(EMAIL_KEY);
  } catch {
    return null;
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(tokenStore.get());
  const [email, setEmail] = useState<string | null>(readEmail());

  // Local only. Also what an expired or revoked session triggers, where calling the server again would just fail.
  const clearSession = useCallback(() => {
    tokenStore.clear();
    try {
      localStorage.removeItem(EMAIL_KEY);
    } catch {
      /* ignore */
    }
    setToken(null);
    setEmail(null);
  }, []);

  useEffect(() => {
    window.addEventListener(AUTH_EXPIRED_EVENT, clearSession);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, clearSession);
  }, [clearSession]);

  const logout = useCallback(async () => {
    try {
      await api.post("/api/auth/logout"); // best effort: if the server is unreachable, the person is still signed out here
    } catch {
      /* ignore */
    }
    clearSession();
  }, [clearSession]);

  const replaceToken = useCallback((next: string) => {
    tokenStore.set(next);
    setToken(next);
  }, []);

  const login = useCallback(async (emailInput: string, password: string) => {
    const res = await api.post<{ access_token: string; email: string }>("/api/auth/login", { email: emailInput, password }, false);
    tokenStore.set(res.access_token);
    try {
      localStorage.setItem(EMAIL_KEY, res.email);
    } catch {
      /* ignore */
    }
    setToken(res.access_token);
    setEmail(res.email);
  }, []);

  const value = useMemo(() => ({ token, email, login, logout, replaceToken }), [token, email, login, logout, replaceToken]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

export function RequireAuth({ children }: { children: ReactNode }) {
  const { token } = useAuth();
  const location = useLocation();
  if (!token) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  return <>{children}</>;
}
