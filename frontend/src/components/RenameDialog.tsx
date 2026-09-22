import { useEffect, useRef, useState } from "react";

interface RenameDialogProps {
  open: boolean;
  initial: string;
  onSave: (value: string) => void;
  onCancel: () => void;
}

/** Modal rename (used where there is no inline row to edit, e.g. the Runs page). */
export default function RenameDialog({ open, initial, onSave, onCancel }: RenameDialogProps) {
  const [value, setValue] = useState(initial);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setValue(initial);
    inputRef.current?.focus();
    inputRef.current?.select();
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") onCancel();
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, initial, onCancel]);

  if (!open) return null;
  const canSave = value.trim().length > 0;

  return (
    <div className="dialog-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onCancel(); }}>
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="rename-title">
        <h3 id="rename-title">Rename chat</h3>
        <input
          ref={inputRef}
          className="dialog-input"
          value={value}
          maxLength={120}
          aria-label="Chat name"
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.nativeEvent.isComposing && canSave) onSave(value);
          }}
        />
        <div className="dialog-actions">
          <button type="button" className="btn btn-ghost" onClick={onCancel}>Cancel</button>
          <button type="button" className="btn btn-primary" onClick={() => onSave(value)} disabled={!canSave}>Save</button>
        </div>
      </div>
    </div>
  );
}
