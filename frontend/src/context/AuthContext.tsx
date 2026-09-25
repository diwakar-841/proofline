import { ReactNode, createContext, useCallback, useContext, useEffect, useState } from "react";
import { API_URL, SESSION_EXPIRED_EVENT, TOKEN_KEY } from "../api";
import { AuthUser } from "../types";

const USER_KEY = "proofline.auth_user";

interface AuthContextValue {
  user: AuthUser | null;
  token: string | null;
  loading: boolean;
  login: (token: string, user: AuthUser) => void;
  logout: () => void;
  updateUser: (user: AuthUser) => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

function readStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

function readStoredUser(): AuthUser | null {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? (JSON.parse(raw) as AuthUser) : null;
  } catch {
    return null;
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(() => readStoredToken());
  const [user, setUser] = useState<AuthUser | null>(() => readStoredUser());
  const [loading, setLoading] = useState(true);

  const login = useCallback((newToken: string, newUser: AuthUser) => {
    setToken(newToken);
    setUser(newUser);
    try {
      localStorage.setItem(TOKEN_KEY, newToken);
      localStorage.setItem(USER_KEY, JSON.stringify(newUser));
    } catch {
      // Storage may be unavailable (private browsing); the session still
      // works for the rest of this in-memory tab session.
    }
  }, []);

  const logout = useCallback(() => {
    // Best-effort: revoke the session server-side (see POST /api/auth/logout)
    // so the token can't be replayed after this point, not just discarded
    // client-side. Fire-and-forget -- a network failure or an already-
    // expired token should never block clearing the local session, which is
    // why this has no .then()/await and swallows its own errors.
    if (token) {
      fetch(`${API_URL}/api/auth/logout`, { method: "POST", headers: { "X-User-Token": token } }).catch(() => {
        // ignore -- the local session is cleared below regardless
      });
    }
    setToken(null);
    setUser(null);
    try {
      localStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(USER_KEY);
    } catch {
      // ignore
    }
  }, [token]);

  // After a successful Profile-page edit (name/username): keep the session
  // token as-is, just refresh the cached user so the top bar / drawer avatar
  // and initials update without a full reload.
  const updateUser = useCallback((updated: AuthUser) => {
    setUser(updated);
    try {
      localStorage.setItem(USER_KEY, JSON.stringify(updated));
    } catch {
      // Storage may be unavailable (private browsing); the session still
      // works for the rest of this in-memory tab session.
    }
  }, []);

  // Any data request the server rejects with 401 while a session token is stored
  // means the session expired or was revoked: log out instead of leaving the UI
  // "signed in" and showing an opaque error on every page.
  useEffect(() => {
    const onExpired = () => logout();
    window.addEventListener(SESSION_EXPIRED_EVENT, onExpired);
    return () => window.removeEventListener(SESSION_EXPIRED_EVENT, onExpired);
  }, [logout]);

  // Confirm the stored token is still valid on load; a token that expired
  // or was revoked server-side shouldn't keep showing a "logged in" UI.
  useEffect(() => {
    let cancelled = false;
    const storedToken = readStoredToken();
    if (!storedToken) {
      setLoading(false);
      return;
    }
    fetch(`${API_URL}/api/auth/me`, { headers: { "X-User-Token": storedToken } })
      .then((response) => {
        if (cancelled) return;
        if (!response.ok) {
          logout();
          return;
        }
        return response.json().then((data: AuthUser) => setUser(data));
      })
      .catch(() => {
        // Network hiccup: keep the locally-cached session rather than
        // logging the user out over a transient failure.
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <AuthContext.Provider value={{ user, token, loading, login, logout, updateUser }}>{children}</AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within an AuthProvider");
  return ctx;
}
