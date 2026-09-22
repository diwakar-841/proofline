import { useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

const PAGE_TITLES: Record<string, string> = {
  "/history": "Runs",
  "/insights": "Insights",
  "/knowledge-base": "Knowledge base",
  "/settings": "System",
  "/profile": "Profile",
};

interface TopBarProps {
  onOpenMenu: () => void;
}

export default function TopBar({ onOpenMenu }: TopBarProps) {
  // TopBar only ever renders inside the authenticated app shell (see
  // App.tsx's RequireAuth guard) — a session-less visitor is redirected to
  // /login before this component mounts, so there is no logged-out state
  // for it to render here.
  const { user } = useAuth();
  const navigate = useNavigate();
  const { pathname } = useLocation();

  return (
    <header className="top-bar">
      <button type="button" className="icon-button menu-toggle" onClick={onOpenMenu} aria-label="Open menu">
        <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M3 5.5H17M3 10H17M3 14.5H17" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </button>
      <span className="top-bar-title">{PAGE_TITLES[pathname] ?? "Proofline"}</span>
      {user ? (
        <button
          type="button"
          className="profile-button"
          onClick={() => navigate("/profile")}
          aria-label="Open your profile"
          title={user.name}
        >
          <span className="profile-avatar">{user.name.charAt(0).toUpperCase()}</span>
        </button>
      ) : (
        <span className="top-bar-spacer" aria-hidden="true" />
      )}
    </header>
  );
}
