import { FormEvent, useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiSend } from "../api";
import { PencilIcon } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { AuthUser } from "../types";

// Mirrors USERNAME_PATTERN in api/routes_auth.py -- catches an obviously
// invalid username before round-tripping to the server.
const USERNAME_PATTERN = /^[a-zA-Z0-9_.]{3,32}$/;

/**
 * Account page reachable by tapping the avatar in the top bar. Deliberately
 * limited to what the backend actually exposes for a user (see
 * `_public_user()` in api/routes_auth.py: id, name, username, email) --
 * no avatar upload, plan/billing, or personalization store exist server
 * side, so this doesn't pretend they do. Name and username are editable
 * in place (`PATCH /api/auth/me`); email isn't, since changing it would
 * need its own re-verification flow the backend doesn't have.
 */
export default function Profile() {
  const { user, logout, updateUser } = useAuth();
  const navigate = useNavigate();
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState("");
  const [username, setUsername] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  if (!user) return null;

  function startEditing() {
    setName(user!.name);
    setUsername(user!.username);
    setError("");
    setEditing(true);
  }

  function cancelEditing() {
    setEditing(false);
    setError("");
  }

  async function saveProfile(event: FormEvent) {
    event.preventDefault();
    const trimmedName = name.trim();
    const trimmedUsername = username.trim();
    if (!trimmedName) {
      setError("Name is required.");
      return;
    }
    if (!USERNAME_PATTERN.test(trimmedUsername)) {
      setError("Username must be 3-32 characters: letters, numbers, '.' or '_'.");
      return;
    }
    setError("");
    setSaving(true);
    try {
      const updated = await apiSend<AuthUser>("PATCH", "/api/auth/me", {
        name: trimmedName,
        username: trimmedUsername,
      });
      updateUser(updated);
      setEditing(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save changes.");
    } finally {
      setSaving(false);
    }
  }

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <div className="page profile-page">
      <div className="page-header">
        <div>
          <div className="eyebrow">Account</div>
          <h2>Profile</h2>
          <p className="lede">Your Proofline account details.</p>
        </div>
      </div>

      <div className="panel info-card profile-card">
        <div className="profile-identity">
          <span className="profile-avatar-lg" aria-hidden="true">
            {user.name.charAt(0).toUpperCase()}
          </span>
          <div>
            <strong className="profile-name">{user.name}</strong>
            <span className="muted profile-username">@{user.username}</span>
          </div>
          {!editing && (
            <button type="button" className="ghost profile-edit-toggle" onClick={startEditing}>
              <PencilIcon /> Edit
            </button>
          )}
        </div>

        {editing ? (
          <form className="profile-edit-form" onSubmit={saveProfile}>
            {error && <p className="field-error">{error}</p>}
            <div className="field">
              <label htmlFor="profile-name">Name</label>
              <input
                id="profile-name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                maxLength={120}
                autoComplete="name"
                disabled={saving}
              />
            </div>
            <div className="field">
              <label htmlFor="profile-username">Username</label>
              <input
                id="profile-username"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                minLength={3}
                maxLength={32}
                autoComplete="username"
                disabled={saving}
              />
            </div>
            <div className="profile-edit-actions">
              <button type="button" className="ghost" onClick={cancelEditing} disabled={saving}>
                Cancel
              </button>
              <button type="submit" className="primary" disabled={saving}>
                {saving ? "Saving…" : "Save changes"}
              </button>
            </div>
          </form>
        ) : (
          <>
            <div className="provider">
              <span>Name</span>
              <strong>{user.name}</strong>
            </div>
            <div className="provider">
              <span>Username</span>
              <strong>{user.username}</strong>
            </div>
          </>
        )}

        <div className="provider">
          <span>Email</span>
          <strong>{user.email}</strong>
        </div>
      </div>

      <div className="panel info-card profile-card">
        <h3>Session</h3>
        <p className="muted" style={{ fontSize: 13, lineHeight: 1.6 }}>
          Signed in on this device. Logging out clears your local session and returns you to the login screen.
        </p>
        <button type="button" className="primary profile-logout" onClick={handleLogout}>
          Log out
        </button>
      </div>
    </div>
  );
}
