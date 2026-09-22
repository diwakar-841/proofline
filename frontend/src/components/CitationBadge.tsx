import { useState } from "react";
import { Citation } from "../types";

export default function CitationBadge({ citation, inline }: { citation: Citation; inline?: boolean }) {
  const [open, setOpen] = useState(false);
  const parts = [
    citation.source ?? "Unknown source",
    citation.page ? `p.${citation.page}` : null,
    citation.modality,
    citation.score != null ? `${(citation.score * 100).toFixed(0)}% match` : null,
  ].filter(Boolean) as string[];

  return (
    <span className={inline ? "citation-wrap citation-wrap-inline" : "citation-wrap"}>
      <button
        type="button"
        className={inline ? "citation-badge citation-badge-inline" : "citation-badge"}
        aria-expanded={open}
        aria-label={`Source ${citation.index}: ${parts.join(", ")}`}
        onClick={() => setOpen((value) => !value)}
        onBlur={() => setOpen(false)}
      >
        {citation.index}
      </button>
      {open && (
        <span className="citation-popover" role="tooltip">
          {parts.map((part, index) => <span key={index}>{part}</span>)}
        </span>
      )}
    </span>
  );
}
