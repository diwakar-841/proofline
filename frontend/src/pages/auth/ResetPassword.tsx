import { FormEvent, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { apiPost } from "../../api";
import AuthLayout from "../../components/AuthLayout";

export default function ResetPassword() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const token = searchParams.get("token") ?? "";

  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState(false);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }
    setBusy(true);
    try {
      await apiPost("/api/auth/reset-password", { token, password, confirm_password: confirmPassword });
      setDone(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "That reset link is invalid or expired.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthLayout
      title="Reset password"
      subtitle="Choose a new password for your account."
      visualHeadline="Almost back in."
      footer={!done ? <Link to="/login">Back to log in</Link> : undefined}
    >
      {!token && <p className="auth-error">This link is missing its reset token. Request a new one from the forgot-password page.</p>}
      {error && <p className="auth-error">{error}</p>}
      {done ? (
        <>
          <p className="auth-success">Your password has been reset.</p>
          <button type="button" className="primary auth-submit" onClick={() => navigate("/login", { replace: true })} style={{ marginTop: 14 }}>
            Go to log in
          </button>
        </>
      ) : (
        <form className="auth-form" onSubmit={onSubmit}>
          <div className="field">
            <label htmlFor="password">New password</label>
            <input
              id="password"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              minLength={8}
              autoComplete="new-password"
            />
            <span className="field-hint">At least 8 characters.</span>
          </div>
          <div className="field">
            <label htmlFor="confirmPassword">Confirm new password</label>
            <input
              id="confirmPassword"
              type="password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              required
              minLength={8}
              autoComplete="new-password"
            />
          </div>
          <button type="submit" className="primary auth-submit" disabled={busy || !token}>
            {busy ? "Saving…" : "Reset password"}
          </button>
        </form>
      )}
    </AuthLayout>
  );
}
