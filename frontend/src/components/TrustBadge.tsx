import { useState } from "react";
import { Arbitration, ConfidenceBreakdown } from "../types";

/**
 * Turns groundedness_score/verified/claim_coverage -- computed by
 * GraderAgent.grade_answer() for every turn already (see agents/grader.py)
 * and wired end-to-end into ChatContext's turn state -- into something a
 * person scanning a demo actually notices, instead of the small monospace
 * "answer-meta" footer line that previously carried this (buried below
 * citations and the collapsed claims panel, same visual weight as
 * everything else on the message).
 *
 * Deliberately placed next to the message label, not the footer: the
 * trust signal is the first thing worth seeing about an answer, not the
 * last. Reuses the existing .badge/.badge.warn pill styling (see
 * index.css) that CitationBadge and the page-header badges already use,
 * so this doesn't introduce a new visual language.
 */
export default function TrustBadge({
  verified,
  score,
  claimCoverage,
  compact = false,
  confidence,
  arbitration,
}: {
  verified: boolean;
  score: number;
  claimCoverage?: number;
  compact?: boolean;
  /** Calibrated confidence breakdown (see evaluation/confidence.py) --
   * optional, additive detail shown inside the existing popover; omitted
   * entirely (no extra chrome) when not available for this turn. */
  confidence?: ConfidenceBreakdown;
  arbitration?: Arbitration;
}) {
  const [open, setOpen] = useState(false);
  const scorePct = Math.round(score * 100);

  if (compact) {
    return (
      <span
        className={verified ? "badge trust-badge compact" : "badge warn trust-badge compact"}
        aria-label={verified ? "Grounded" : "Low confidence"}
      >
        <span className="trust-dot" aria-hidden="true" />
        {verified ? "Grounded" : "Low confidence"}
      </span>
    );
  }

  return (
    <span className="trust-badge-wrap">
      <button
        type="button"
        className={verified ? "badge trust-badge" : "badge warn trust-badge"}
        aria-expanded={open}
        aria-label={
          verified
            ? `Fully grounded, ${scorePct}% groundedness score. Click for details.`
            : `Low confidence, needs review, ${scorePct}% groundedness score. Click for details.`
        }
        onClick={() => setOpen((value) => !value)}
        onBlur={() => setOpen(false)}
      >
        <span className="trust-dot" aria-hidden="true" />
        {verified ? "Fully grounded" : "Low confidence"}
      </button>
      {open && (
        <span className="trust-popover" role="tooltip">
          <span>{scorePct}% groundedness score</span>
          {claimCoverage !== undefined && <span>{Math.round(claimCoverage * 100)}% of claims supported by a citation</span>}
          <span>{verified ? "Passed this pipeline's grounding + citation checks." : "Fell short of the grounding threshold even after a correction pass — treat it as a starting point, not a final answer."}</span>
          {confidence !== undefined && (
            <>
              <span>{Math.round(confidence.overall * 100)}% calibrated confidence (retrieval quality, verifier agreement, source freshness{confidence.model_fit_quality !== 1 ? ", model fit" : ""})</span>
              {confidence.notes.map((note) => <span key={note}>{note}</span>)}
            </>
          )}
          {arbitration?.ran && (
            <span>
              Independent verifier check: {Math.round((1 - (arbitration.score_spread ?? 0)) * 100)}% agreement with the primary grader.
            </span>
          )}
          {arbitration?.contradictions && arbitration.contradictions.length > 0 && (
            <span>{arbitration.contradictions.length} potential contradiction{arbitration.contradictions.length > 1 ? "s" : ""} flagged between claims.</span>
          )}
        </span>
      )}
    </span>
  );
}
