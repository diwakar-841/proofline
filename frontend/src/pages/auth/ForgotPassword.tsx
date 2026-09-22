import { FormEvent, useState } from "react";
import { Link } from "react-router-dom";
import { apiPost } from "../../api";
import AuthLayout from "../../components/AuthLayout";

export default function ForgotPassword() {
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [sent, setSent] = useState(false);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await apiPost<{ message: string }>("/api/auth/forgot-password", { email });
      setSent(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthLayout
      title="Forgot password"
      subtitle="Enter your account email and we'll send you a link to reset your password."
      visualHeadline="We'll get you back in."
      footer={<Link to="/login">Back to log in</Link>}
    >
      {error && <p className="auth-error">{error}</p>}
      {sent ? (
        <p className="auth-success">If an account exists for that email, a reset link has been sent. Check your inbox.</p>
      ) : (
        <form className="auth-form" onSubmit={onSubmit}>
          <div className="field">
            <label htmlFor="email">Email</label>
            <input id="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
          </div>
          <button type="submit" className="primary auth-submit" disabled={busy}>
            {busy ? "Sending…" : "Send reset link"}
          </button>
        </form>
      )}
    </AuthLayout>
  );
}
