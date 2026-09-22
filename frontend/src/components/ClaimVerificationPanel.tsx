import { useState } from "react";
import { ClaimCheck } from "../types";

/**
 * Surfaces GraderAgent.grade_answer's per-claim decomposition (see
 * agents/grader.py) -- computed for every turn already, but previously
 * only ever used to compute the aggregate claimCoverage percentage shown
 * in the answer-meta line. This shows *which* claims passed verification
 * and which didn't, and which numbered sources back each one.
 *
 * Deliberately collapsed by default and opt-in per message: this is
 * detail for someone actively checking the answer's work, not something
 * that should visually dominate every reply.
 */
export default function ClaimVerificationPanel({ claims }: { claims: ClaimCheck[] }) {
  const [open, setOpen] = useState(false);
  if (!claims.length) return null;
  const unsupportedCount = claims.filter((claim) => !claim.supported).length;

  return (
    <div className="claims-panel">
      <button
        type="button"
        className="claims-toggle"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        {open ? "Hide" : "Show"} claim-level verification ({claims.length - unsupportedCount}/{claims.length} supported)
      </button>
      {open && (
        <ul className="claims-list">
          {claims.map((claim, index) => (
            <li key={index} className={claim.supported ? "claim-item supported" : "claim-item unsupported"}>
              <span className="claim-indicator" aria-hidden="true">{claim.supported ? "✓" : "!"}</span>
              <span className="claim-text">{claim.claim}</span>
              {claim.citation_indices.length > 0 && (
                <span className="claim-citations">
                  {claim.citation_indices.map((index2) => (
                    <span className="claim-citation-chip" key={index2}>{index2}</span>
                  ))}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
