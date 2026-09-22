import { FormEvent, useEffect, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { apiPost } from "../../api";
import AuthLayout from "../../components/AuthLayout";

const SET_PASSWORD_TOKEN_KEY = "proofline.set_password_token";

interface VerifyResponse {
  message: string;
  set_password_token: string;
}

export default function VerifyEmail() {
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const stateEmail = (location.state as { email?: string } | null)?.email ?? "";

  const [email, setEmail] = useState(stateEmail);
  const [otp, setOtp] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [resent, setResent] = useState(false);

  const linkToken = searchParams.get("token");

  function goToSetPassword(setPasswordToken: string) {
    try {
      sessionStorage.setItem(SET_PASSWORD_TOKEN_KEY, setPasswordToken);
    } catch {
      // ignore — SetPassword also accepts the token via navigation state
    }
    navigate("/set-password", { state: { setPasswordToken } });
  }

  // Verifying by clicking the emailed link: the token arrives as a query
  // param, so verify it automatically instead of making the user retype an
  // OTP they don't have handy in that flow.
  useEffect(() => {
    if (!linkToken) return;
    setBusy(true);
    setError("");
    apiPost<VerifyResponse>("/api/auth/verify-email-link", { token: linkToken })
      .then((result) => goToSetPassword(result.set_password_token))
      .catch((err) => setError(err instanceof Error ? err.message : "That verification link is invalid or expired."))
      .finally(() => setBusy(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [linkToken]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const result = await apiPost<VerifyResponse>("/api/auth/verify-otp", { email, otp });
      goToSetPassword(result.set_password_token);
    } catch (err) {
      setError(err instanceof Error ? err.message : "That code is invalid or expired.");
    } finally {
      setBusy(false);
    }
  }

  async function resend() {
    setError("");
    setResent(false);
    try {
      await apiPost("/api/auth/resend-verification", { email });
      setResent(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Couldn't resend the code.");
    }
  }

  if (linkToken) {
    return (
      <AuthLayout
        step={2}
        totalSteps={3}
        title="Verifying your email…"
        subtitle="Hang on a moment while we confirm the link."
        visualHeadline="Almost there."
      >
        {error && (
          <>
            <p className="auth-error">{error}</p>
            <p className="auth-lede" style={{ marginTop: 14 }}>
              You can also <Link to="/verify-email" state={{ email }}>enter your code manually</Link>.
            </p>
          </>
        )}
      </AuthLayout>
    );
  }

  return (
    <AuthLayout
      step={2}
      totalSteps={3}
      title="Verify your email"
      subtitle="Enter the 6-digit code we emailed you, or use the verification link in that same email instead."
      visualHeadline="Almost there."
      footer={
        <>
          <button type="button" className="auth-link-button" onClick={resend}>Resend code</button>
          <Link to="/login">Back to log in</Link>
        </>
      }
    >
      {error && <p className="auth-error">{error}</p>}
      {resent && <p className="auth-success">A new code has been sent.</p>}
      <form className="auth-form" onSubmit={onSubmit}>
        <div className="field">
          <label htmlFor="email">Email</label>
          <input id="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
        </div>
        <div className="field">
          <label htmlFor="otp">Verification code</label>
          <div className="otp-row">
            <input
              id="otp"
              value={otp}
              onChange={(e) => setOtp(e.target.value.replace(/\D/g, "").slice(0, 6))}
              required
              inputMode="numeric"
              pattern="[0-9]*"
              autoComplete="one-time-code"
              maxLength={6}
              placeholder="000000"
            />
          </div>
        </div>
        <button type="submit" className="primary auth-submit" disabled={busy}>
          {busy ? "Verifying…" : "Verify email"}
        </button>
      </form>
    </AuthLayout>
  );
}
