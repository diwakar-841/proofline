import { KeyboardEvent as ReactKeyboardEvent, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { DotsIcon, DownloadIcon, PencilIcon, PinIcon, TrashIcon } from "./Icons";

interface ChatMenuProps {
  /** Used for the accessible name: "Actions for <title>". */
  label: string;
  pinned: boolean;
  onRename: () => void;
  onTogglePin: () => void;
  onExport: () => void;
  onDelete: () => void;
  className?: string;
}

const MENU_WIDTH = 208;
const MENU_GAP = 6;
const EDGE = 8;

/**
 * The "⋯" button on a chat, and its menu (Rename, Pin, Export, Delete).
 *
 * The menu is rendered in a portal with fixed positioning: the chat list lives
 * inside a scrolling drawer, and an absolutely positioned menu there would be
 * clipped by it.
 */
export default function ChatMenu({ label, pinned, onRename, onTogglePin, onExport, onDelete, className }: ChatMenuProps) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const buttonRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  // Place the menu under the button, flipping above it (and clamping to the
  // viewport) when there isn't room below. Returns false if the button is no
  // longer on screen.
  function place(): boolean {
    if (!buttonRef.current || !menuRef.current) return true;
    const anchor = buttonRef.current.getBoundingClientRect();
    if (anchor.bottom < 0 || anchor.top > window.innerHeight) return false;
    const height = menuRef.current.offsetHeight;
    const left = Math.min(Math.max(EDGE, anchor.right - MENU_WIDTH), window.innerWidth - MENU_WIDTH - EDGE);
    let top = anchor.bottom + MENU_GAP;
    if (top + height > window.innerHeight - EDGE) top = Math.max(EDGE, anchor.top - height - MENU_GAP);
    setPos({ top, left });
    return true;
  }

  useLayoutEffect(() => {
    if (open) place();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => {
    if (!open) return;
    menuRef.current?.querySelector<HTMLButtonElement>("button")?.focus({ preventScroll: true });
    function onPointerDown(event: MouseEvent) {
      const target = event.target as Node;
      if (menuRef.current?.contains(target) || buttonRef.current?.contains(target)) return;
      setOpen(false);
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setOpen(false);
        buttonRef.current?.focus();
      }
    }
    // Follow the button while the page or list scrolls (a scroll that is still
    // in flight when the menu opens must not dismiss it); close only if the
    // button has left the screen.
    const follow = () => { if (!place()) setOpen(false); };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", follow);
    window.addEventListener("scroll", follow, true);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", follow);
      window.removeEventListener("scroll", follow, true);
    };
  }, [open]);

  function run(action: () => void) {
    setOpen(false);
    action();
  }

  function onMenuKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const items = Array.from(menuRef.current?.querySelectorAll<HTMLButtonElement>("button") ?? []);
    const index = items.indexOf(document.activeElement as HTMLButtonElement);
    const next = event.key === "ArrowDown" ? (index + 1) % items.length : (index - 1 + items.length) % items.length;
    items[next]?.focus();
  }

  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        className={`kebab-button${open ? " open" : ""}${className ? ` ${className}` : ""}`}
        aria-label={`Actions for ${label}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={(event) => { event.stopPropagation(); setOpen((value) => !value); }}
      >
        <DotsIcon />
      </button>
      {open &&
        createPortal(
          <div
            ref={menuRef}
            className="menu-popover"
            role="menu"
            aria-label={`Actions for ${label}`}
            style={{ top: pos.top, left: pos.left, width: MENU_WIDTH }}
            onKeyDown={onMenuKeyDown}
          >
            <button type="button" role="menuitem" className="menu-item" onClick={() => run(onRename)}>
              <PencilIcon /> Rename
            </button>
            <button type="button" role="menuitem" className="menu-item" onClick={() => run(onTogglePin)}>
              <PinIcon filled={pinned} /> {pinned ? "Unpin" : "Pin to top"}
            </button>
            <button type="button" role="menuitem" className="menu-item" onClick={() => run(onExport)}>
              <DownloadIcon /> Export chat
            </button>
            <div className="menu-separator" role="separator" />
            <button type="button" role="menuitem" className="menu-item menu-item-danger" onClick={() => run(onDelete)}>
              <TrashIcon /> Delete
            </button>
          </div>,
          document.body,
        )}
    </>
  );
}
