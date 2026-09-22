import { FormEvent, useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { apiPost } from "../../api";
import { useAuth } from "../../context/AuthContext";
import { AuthUser } from "../../types";
import AuthLayout from "../../components/AuthLayout";

const SET_PASSWORD_TOKEN_KEY = "proofline.set_password_token";

interface SetPasswordResponse {
  token: string;
  user: AuthUser;
}

export default function SetPassword() {
  const navigate = useNavigate();
  const location = useLocation();
  const { login } = useAuth();

  const [setPasswordToken, setSetPasswordToken] = useState<string | null>(
    (location.state as { setPasswordToken?: string } | null)?.setPasswordToken ?? null
  );
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (setPasswordToken) return;
    try {
      const stored = sessionStorage.getItem(SET_PASSWORD_TOKEN_KEY);
      if (stored) setSetPasswordToken(stored);
    } catch {
      // ignore
    }
  }, [setPasswordToken]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (!setPasswordToken) {
      setError("Your verification session has expired. Please verify your email again.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }
    setBusy(true);
    try {
      const result = await apiPost<SetPasswordResponse>("/api/auth/set-password", {
        set_password_token: setPasswordToken,
        password,
        confirm_password: confirmPassword,
      });
      try { sessionStorage.removeItem(SET_PASSWORD_TOKEN_KEY); } catch { /* ignore */ }
      login(result.token, result.user);
      navigate("/", { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Couldn't set your password.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthLayout
      step={3}
      totalSteps={3}
      title="Set your password"
      subtitle="Your email is verified. Choose a password to finish creating your account."
      visualHeadline="One last step."
    >
      {!setPasswordToken && (
        <p className="auth-error">
          We couldn't find a verification session. <Link to="/verify-email">Verify your email</Link> again to continue.
        </p>
      )}
      {error && <p className="auth-error">{error}</p>}
      <form className="auth-form" onSubmit={onSubmit}>
        <div className="field">
          <label htmlFor="password">Password</label>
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
          <label htmlFor="confirmPassword">Confirm password</label>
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
        <button type="submit" className="primary auth-submit" disabled={busy || !setPasswordToken}>
          {busy ? "Saving…" : "Set password & continue"}
        </button>
      </form>
    </AuthLayout>
  );
}
