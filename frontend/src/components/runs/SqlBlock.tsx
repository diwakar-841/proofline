import { useState } from "react";
import { useToast } from "../Toast";
import { CheckIcon, CopyIcon } from "../Icons";
import { copyText } from "../../utils/exportChat";

/** A read-only SQL statement the pipeline executed, with a copy button. */
export default function SqlBlock({ sql }: { sql: string }) {
  const [copied, setCopied] = useState(false);
  const { toast } = useToast();

  async function copy() {
    const ok = await copyText(sql);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } else {
      toast("Couldn't copy to the clipboard", "error");
    }
  }

  return (
    <div className="sql-block">
      <div className="sql-block-head">
        <span className="mini-chip mini-chip-blue">SQL</span>
        <button type="button" className="text-button" onClick={() => void copy()} aria-label="Copy SQL">
          {copied ? <CheckIcon /> : <CopyIcon />} {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <code>{sql}</code>
    </div>
  );
}
