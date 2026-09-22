import { useState } from "react";
import SqlBlock from "./SqlBlock";
import { plural } from "../../utils/format";

/**
 * The SQL a turn executed, tucked behind a toggle under the answer that ran it.
 * Statements can be long, so they stay closed until asked for -- the same
 * pattern as the correction trace beside it.
 */
export default function SqlDropdown({ queries }: { queries: string[] }) {
  const [open, setOpen] = useState(false);
  if (queries.length === 0) return null;

  return (
    <div className="run-trace run-sql">
      <div className="activity">
        <button type="button" className="activity-toggle" onClick={() => setOpen((value) => !value)} aria-expanded={open}>
          <span className="eyebrow">SQL executed</span>
          <span className="activity-count">{plural(queries.length, "query", "queries")}</span>
          <span className="activity-chevron" aria-hidden="true">{open ? "▾" : "▸"}</span>
        </button>
        {open && queries.map((sql, index) => <SqlBlock key={index} sql={sql} />)}
      </div>
    </div>
  );
}
