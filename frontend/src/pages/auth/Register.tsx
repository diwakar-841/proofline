import { FormEvent, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { apiGet, apiPost } from "../../api";
import AuthLayout from "../../components/AuthLayout";

/** Debounces a live "is this taken?" check against the backend so the
 * register form can flag a duplicate username/email before submit. */
function useAvailability(value: string, path: string, minLength: number) {
  const [status, setStatus] = useState<"idle" | "checking" | "available" | "taken">("idle");

  useEffect(() => {
    if (value.trim().length < minLength) {
      setStatus("idle");
      return;
    }
    setStatus("checking");
    // `cancelled` also discards a response that is still in flight when the
    // value changes; clearing the timer alone let an older, slower answer
    // overwrite the status of what is currently typed.
    let cancelled = false;
    const timer = setTimeout(() => {
      apiGet<{ available: boolean }>(`${path}${encodeURIComponent(value.trim())}`)
        .then((result) => { if (!cancelled) setStatus(result.available ? "available" : "taken"); })
        .catch(() => { if (!cancelled) setStatus("idle"); });
    }, 450);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [value, path, minLength]);

  return status;
}

export default function Register() {
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  // The e-mail lets the server tell "taken by someone else" from "left over from my own
  // earlier, unfinished attempt".
  const usernameStatus = useAvailability(username, `/api/auth/check-username?email=${encodeURIComponent(email.trim())}&username=`, 3);
  const emailStatus = useAvailability(email, "/api/auth/check-email?email=", 5);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (usernameStatus === "taken") { setError("That username is already taken."); return; }
    if (emailStatus === "taken") { setError("An account with this email already exists."); return; }
    setBusy(true);
    try {
      await apiPost("/api/auth/register", { name, username, email });
      navigate("/verify-email", { state: { email } });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Registration failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthLayout
      step={1}
      totalSteps={3}
      title="Create your account"
      subtitle="Register with your name, a username, and an email — we'll send a verification code to that email address."
      visualHeadline="Get started in minutes."
      footer={
        <>
          <span className="muted">Already have an account?</span>
          <Link to="/login">Log in</Link>
        </>
      }
    >
      {error && <p className="auth-error">{error}</p>}
      <form className="auth-form" onSubmit={onSubmit}>
        <div className="field">
          <label htmlFor="name">Name</label>
          <input id="name" value={name} onChange={(e) => setName(e.target.value)} required maxLength={120} autoComplete="name" />
        </div>
        <div className="field">
          <label htmlFor="username">Username</label>
          <input id="username" value={username} onChange={(e) => setUsername(e.target.value)} required minLength={3} maxLength={32} autoComplete="username" />
          {usernameStatus === "checking" && <span className="field-hint">Checking availability…</span>}
          {usernameStatus === "available" && <span className="field-hint" style={{ color: "var(--lime)" }}>Username is available</span>}
          {usernameStatus === "taken" && <span className="field-error">This username is already taken</span>}
        </div>
        <div className="field">
          <label htmlFor="email">Email</label>
          <input id="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
          <span className="field-hint">We'll email a one-time verification code to this address.</span>
          {emailStatus === "checking" && <span className="field-hint">Checking availability…</span>}
          {emailStatus === "taken" && <span className="field-error">An account with this email already exists</span>}
        </div>
        <button type="submit" className="primary auth-submit" disabled={busy}>
          {busy ? "Sending code…" : "Create account"}
        </button>
      </form>
    </AuthLayout>
  );
}
