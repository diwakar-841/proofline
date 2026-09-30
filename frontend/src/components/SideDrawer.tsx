import { useEffect, useMemo, useRef, useState } from "react";
import { NavLink, useNavigate } from "react-router-dom";
import ChatMenu from "./ChatMenu";
import { PinIcon, SearchIcon } from "./Icons";
import { useChat } from "../context/ChatContext";
import { DOCKED_SIDEBAR_QUERY, useMediaQuery } from "../hooks/useMediaQuery";
import { useConversationActions } from "../hooks/useConversationActions";
import { Conversation } from "../types";
import { DAY_GROUP_ORDER, dayGroup } from "../utils/format";

interface SideDrawerProps {
  open: boolean;
  onClose: () => void;
}

const toolLinks = [
  {
    to: "/history",
    label: "Runs",
    icon: (
      <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="10" cy="10" r="6.6" stroke="currentColor" strokeWidth="1.5" />
        <path d="M10 6.4V10L12.6 11.6" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
  },
  {
    to: "/knowledge-base",
    label: "Knowledge base",
    icon: (
      <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M3.4 4.9C3.4 4.1 4.1 3.4 4.9 3.4H8.3C9.5 3.4 10.4 4.4 10.4 5.5V16.6C10.4 15.8 9.7 15.1 8.9 15.1H3.4V4.9Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
        <path d="M16.6 4.9C16.6 4.1 15.9 3.4 15.1 3.4H11.7C10.5 3.4 9.6 4.4 9.6 5.5V16.6C9.6 15.8 10.3 15.1 11.1 15.1H16.6V4.9Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
      </svg>
    ),
  },
  {
    to: "/insights",
    label: "Insights",
    icon: (
      <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M4 16.6V11M10 16.6V6.4M16 16.6V9.2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
  },
  {
    to: "/settings",
    label: "System",
    icon: (
      <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="10" cy="10" r="2.5" stroke="currentColor" strokeWidth="1.5" />
        <path
          d="M10 3.3V5.1M10 14.9V16.7M16.7 10H14.9M5.1 10H3.3M14.6 5.4L13.3 6.7M6.7 13.3L5.4 14.6M14.6 14.6L13.3 13.3M6.7 6.7L5.4 5.4"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
      </svg>
    ),
  },
];

interface ChatGroup {
  label: string;
  items: Conversation[];
  pinned?: boolean;
}

/** Inline rename: Enter saves, Escape cancels, leaving the field saves. */
function RenameField({ initial, onCommit, onCancel }: { initial: string; onCommit: (value: string) => void; onCancel: () => void }) {
  const [value, setValue] = useState(initial);
  const ref = useRef<HTMLInputElement | null>(null);
  const finished = useRef(false);

  useEffect(() => {
    ref.current?.focus();
    ref.current?.select();
  }, []);

  function finish(save: boolean) {
    if (finished.current) return;
    finished.current = true;
    if (save) onCommit(value);
    else onCancel();
  }

  return (
    <input
      ref={ref}
      className="chat-rename-input"
      value={value}
      maxLength={120}
      aria-label="Rename chat"
      onChange={(event) => setValue(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === "Enter" && !event.nativeEvent.isComposing) {
          event.preventDefault();
          finish(true);
        } else if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          finish(false);
        }
      }}
      onBlur={() => finish(true)}
    />
  );
}

export default function SideDrawer({ open, onClose }: SideDrawerProps) {
  const { conversations, conversationsError, activeConversationId, selectConversation, newChat, busy } = useChat();
  const actions = useConversationActions();
  const [query, setQuery] = useState("");
  const navigate = useNavigate();
  const docked = useMediaQuery(DOCKED_SIDEBAR_QUERY);
  // Off-canvas and closed: hide it from assistive tech AND take it out of the
  // tab order (`inert`); it used to stay focusable while `aria-hidden`.
  const hidden = !docked && !open;
  const asideRef = useRef<HTMLElement | null>(null);

  // Set imperatively: React 18 and 19 disagree on how the `inert` prop is
  // rendered (19 treats "" as false), but the DOM attribute works in both.
  useEffect(() => {
    const node = asideRef.current;
    if (!node) return;
    if (hidden) node.setAttribute("inert", "");
    else node.removeAttribute("inert");
  }, [hidden]);

  useEffect(() => {
    if (!open || docked) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, docked, onClose]);

  const groups = useMemo<ChatGroup[]>(() => {
    const term = query.trim().toLowerCase();
    const filtered = term ? conversations.filter((c) => c.title.toLowerCase().includes(term)) : conversations;
    if (term) return filtered.length ? [{ label: `${filtered.length} ${filtered.length === 1 ? "result" : "results"}`, items: filtered }] : [];
    const result: ChatGroup[] = [];
    const pinned = filtered.filter((c) => c.pinned);
    if (pinned.length) result.push({ label: "Pinned", items: pinned, pinned: true });
    const rest = filtered.filter((c) => !c.pinned);
    for (const label of DAY_GROUP_ORDER) {
      const items = rest.filter((c) => dayGroup(c.created_at) === label);
      if (items.length) result.push({ label, items });
    }
    return result;
  }, [conversations, query]);

  function handleNewChat() {
    // newChat() itself no-ops while busy (see ChatContext) -- guarded here
    // too so a click while an answer is streaming doesn't navigate away
    // and close the drawer over a switch that didn't actually happen.
    if (busy) return;
    newChat();
    navigate("/");
    onClose();
  }

  function handleSelect(id: string) {
    if (busy) return;
    selectConversation(id);
    navigate("/");
    onClose();
  }

  return (
    <>
      {open && !docked && <div className="drawer-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside ref={asideRef} className={open ? "drawer open" : "drawer"} aria-hidden={hidden} aria-label="Main navigation">
        <div className="drawer-header">
          <button
            type="button"
            className="brand brand-button"
            onClick={handleNewChat}
            disabled={busy}
            aria-label="Go to Proofline home"
            title={busy ? "Wait for the current answer to finish" : undefined}
          >
            <div className="brand-mark">P</div>
            <div className="brand-copy"><strong>Proofline</strong><span>self-correcting RAG</span></div>
          </button>
          <button type="button" className="drawer-close" onClick={onClose} aria-label="Close menu">
            <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M5 5L15 15M15 5L5 15" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
        </div>

        <button
          type="button"
          className="new-chat-button"
          onClick={handleNewChat}
          disabled={busy}
          title={busy ? "Wait for the current answer to finish" : undefined}
        >
          <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <path d="M10 4.2V15.8M4.2 10H15.8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
          New chat
        </button>

        <div className="drawer-search">
          <SearchIcon />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search chats"
            aria-label="Search chat history"
          />
        </div>

        <nav className="chat-history-list" aria-label="Chat history">
          {conversationsError && <p className="badge warn">{conversationsError}</p>}
          {!conversationsError && groups.length === 0 && (
            <p className="muted drawer-empty">{conversations.length === 0 ? "No chats yet. Ask your first question." : "No matching chats."}</p>
          )}
          {groups.map((group) => (
            <section className="chat-group" key={group.label} aria-label={group.label}>
              <div className="rail-label chat-group-label">
                {group.pinned && <PinIcon filled className="chat-group-pin" />}
                {group.label}
              </div>
              {group.items.map((conversation) => {
                const title = conversation.title || "New conversation";
                const renaming = actions.renamingId === conversation.id;
                return (
                  <div
                    key={conversation.id}
                    className={`chat-row${conversation.id === activeConversationId ? " active" : ""}${renaming ? " renaming" : ""}`}
                  >
                    {renaming ? (
                      <RenameField
                        initial={title}
                        onCommit={(value) => void actions.commitRename(conversation.id, value)}
                        onCancel={actions.cancelRename}
                      />
                    ) : (
                      <>
                        <button
                          type="button"
                          className="chat-row-main"
                          onClick={() => handleSelect(conversation.id)}
                          disabled={busy && conversation.id !== activeConversationId}
                          title={busy && conversation.id !== activeConversationId ? "Wait for the current answer to finish" : title}
                        >
                          <span className="chat-history-title">{title}</span>
                        </button>
                        <ChatMenu
                          label={title}
                          pinned={!!conversation.pinned}
                          onRename={() => actions.startRename(conversation.id)}
                          onTogglePin={() => void actions.togglePin(conversation)}
                          onExport={() => void actions.exportChat(conversation)}
                          onDelete={() => actions.askDelete(conversation)}
                        />
                      </>
                    )}
                  </div>
                );
              })}
            </section>
          ))}
        </nav>

        <nav className="nav-links drawer-tools" aria-label="Tools">
          {toolLinks.map((link) => (
            <NavLink key={link.to} to={link.to} className={({ isActive }) => isActive ? "nav-link active" : "nav-link"} onClick={onClose}>
              <span className="nav-icon">{link.icon}</span><span className="nav-label">{link.label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <span><span className="status-dot" /> Pipeline online</span>
          <small>Evidence-first answers for teams that need to trust the next sentence.</small>
        </div>
      </aside>
      {actions.dialog}
    </>
  );
}
