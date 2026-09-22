import { useState } from "react";
import { TraceStep } from "../types";

interface AgentActivityPanelProps {
  steps: TraceStep[];
  /** Set to false to render a past, already-completed trace (e.g. in Runs)
   * instead of a live in-progress one. */
  live?: boolean;
}

/**
 * Collapsible like ClaimVerificationPanel: a live trace starts open so the
 * user can watch it work, but a recorded trace attached to a past message
 * starts closed and expands on click, instead of always rendering in full.
 */
export default function AgentActivityPanel({ steps, live = true }: AgentActivityPanelProps) {
  const [open, setOpen] = useState(live);

  return (
    <div className="activity">
      <button
        type="button"
        className="activity-toggle"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        <span className="eyebrow">Correction trace</span>
        {live ? (
          <span className="activity-live">LIVE</span>
        ) : (
          <span className="activity-count">{steps.length} step{steps.length === 1 ? "" : "s"}</span>
        )}
        <span className="activity-chevron" aria-hidden="true">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        steps.length === 0 ? (
          <div className="activity-step">
            <span>●</span> {live ? "starting the evidence pipeline" : "no steps recorded"}
          </div>
        ) : (
          steps.map((step, index) => (
            <div className="activity-step" key={`${step.node}-${index}`}>
              <span>{index + 1}</span>
              <div>
                <strong>{step.node.replace(/_/g, " ")}</strong>
                <small>{step.detail}</small>
              </div>
            </div>
          ))
        )
      )}
    </div>
  );
}
