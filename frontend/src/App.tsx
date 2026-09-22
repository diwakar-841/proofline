import { ReactNode, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import Chat from "./pages/Chat";
import History from "./pages/History";
import Insights from "./pages/Insights";
import KnowledgeBase from "./pages/KnowledgeBase";
import Settings from "./pages/Settings";
import Profile from "./pages/Profile";
import Register from "./pages/auth/Register";
import VerifyEmail from "./pages/auth/VerifyEmail";
import SetPassword from "./pages/auth/SetPassword";
import Login from "./pages/auth/Login";
import ForgotPassword from "./pages/auth/ForgotPassword";
import ResetPassword from "./pages/auth/ResetPassword";
import TopBar from "./components/TopBar";
import SideDrawer from "./components/SideDrawer";
import { ChatProvider } from "./context/ChatContext";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { ToastProvider } from "./components/Toast";

/** Shown for the brief moment the stored session token is being confirmed
 * against the server, so a page load never flashes chat then a redirect to
 * login (or the reverse). */
function SessionCheck() {
  return (
    <div className="app-splash" role="status" aria-live="polite">
      <span className="brand-mark">P</span>
    </div>
  );
}

/** Chat and the rest of the app only ever render for a signed-in session —
 * anyone without one is sent straight to /login, so there is no logged-out
 * state for these pages to handle. */
function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  const location = useLocation();
  if (loading) return <SessionCheck />;
  if (!user) {
    return <Navigate to="/login" replace state={{ from: `${location.pathname}${location.search}` }} />;
  }
  return <>{children}</>;
}

/** The auth pages (login, register, verify, ...) are for signed-out
 * visitors only — an already-authenticated session skips straight to chat. */
function RequireGuest({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) return <SessionCheck />;
  if (user) return <Navigate to="/" replace />;
  return <>{children}</>;
}

function AppShell() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <div className="app-shell">
      <TopBar onOpenMenu={() => setMenuOpen(true)} />
      <SideDrawer open={menuOpen} onClose={() => setMenuOpen(false)} />
      <main className="main-canvas">
        <Routes>
          <Route path="/" element={<Chat />} />
          <Route path="/history" element={<History />} />
          <Route path="/insights" element={<Insights />} />
          <Route path="/knowledge-base" element={<KnowledgeBase />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/profile" element={<Profile />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <ToastProvider>
      <ChatProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/register" element={<RequireGuest><Register /></RequireGuest>} />
            <Route path="/verify-email" element={<RequireGuest><VerifyEmail /></RequireGuest>} />
            <Route path="/set-password" element={<RequireGuest><SetPassword /></RequireGuest>} />
            <Route path="/login" element={<RequireGuest><Login /></RequireGuest>} />
            <Route path="/forgot-password" element={<RequireGuest><ForgotPassword /></RequireGuest>} />
            <Route path="/reset-password" element={<RequireGuest><ResetPassword /></RequireGuest>} />
            <Route
              path="/*"
              element={
                <RequireAuth>
                  <AppShell />
                </RequireAuth>
              }
            />
          </Routes>
        </BrowserRouter>
      </ChatProvider>
      </ToastProvider>
    </AuthProvider>
  );
}
