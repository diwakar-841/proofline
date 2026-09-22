import { ReactNode } from "react";
import { Link } from "react-router-dom";

const HIGHLIGHTS = [
  {
    title: "Self-correcting retrieval",
    body: "When retrieved passages don't hold up, Proofline rewrites the query and tries again automatically.",
  },
  {
    title: "Multi-agent verification",
    body: "Planner, grader, and generator agents check each other's work before an answer ever reaches you.",
  },
  {
    title: "Grounded, cited answers",
    body: "Every claim traces back to a source passage — or Proofline says so instead of guessing.",
  },
];

interface AuthLayoutProps {
  /** Short label above the title, e.g. an eyebrow tagline. Ignored if `step` is set. */
  eyebrow?: string;
  /** Current step number for multi-step flows (register -> verify -> set password). */
  step?: number;
  totalSteps?: number;
  title: string;
  subtitle: string;
  visualHeadline?: string;
  children: ReactNode;
  /** Trailing links row, e.g. "Forgot password? / Create an account". */
  footer?: ReactNode;
}

export default function AuthLayout({
  eyebrow,
  step,
  totalSteps,
  title,
  subtitle,
  visualHeadline = "Answers that check their own work.",
  children,
  footer,
}: AuthLayoutProps) {
  return (
    <div className="auth-page">
      <aside className="auth-visual" aria-hidden="true">
        <div className="auth-visual-inner">
          <span className="auth-brand-lockup">
            <span className="brand-mark">P</span>
            <span>Proofline</span>
          </span>
          <div className="auth-visual-copy">
            <p className="eyebrow">Self-correcting RAG pipeline</p>
            <h2>{visualHeadline}</h2>
            <p className="auth-visual-lede">
              A planner, a grader, and a generator agent work a question until the answer is grounded in your
              documents — or tell you plainly when it isn't.
            </p>
          </div>
          <ul className="auth-highlights">
            {HIGHLIGHTS.map((item) => (
              <li key={item.title}>
                <span className="auth-highlight-dot" aria-hidden="true" />
                <div>
                  <strong>{item.title}</strong>
                  <p>{item.body}</p>
                </div>
              </li>
            ))}
          </ul>
        </div>
      </aside>

      <main className="auth-form-panel">
        <div className="auth-form-panel-inner">
          <Link to="/login" className="auth-brand-lockup auth-mobile-brand">
            <span className="brand-mark">P</span>
            <span>Proofline</span>
          </Link>

          {step && totalSteps ? (
            <div className="auth-progress">
              <div className="auth-progress-track">
                <span style={{ width: `${(step / totalSteps) * 100}%` }} />
              </div>
              <span className="auth-progress-label">
                Step {step} of {totalSteps}
              </span>
            </div>
          ) : eyebrow ? (
            <p className="eyebrow auth-eyebrow">{eyebrow}</p>
          ) : null}

          <h1 className="auth-title">{title}</h1>
          <p className="auth-lede">{subtitle}</p>

          {children}

          {footer && <div className="auth-links">{footer}</div>}
        </div>
      </main>
    </div>
  );
}
