import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { AUTH_EXPIRED_EVENT, api, tokenStore } from "../services/api";

interface AuthValue {
  token: string | null;
  email: string | null;
  login: (email: string, password: string) => Promise<void>;
  logout: () => void;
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

  const logout = useCallback(() => {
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
    window.addEventListener(AUTH_EXPIRED_EVENT, logout);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, logout);
  }, [logout]);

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

  const value = useMemo(() => ({ token, email, login, logout }), [token, email, login, logout]);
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
