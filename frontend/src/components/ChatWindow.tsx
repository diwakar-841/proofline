import { ChangeEvent, useEffect, useRef, useState } from "react";
import AnswerText from "./AnswerText";
import TrustBadge from "./TrustBadge";
import { CloseIcon, CopyIcon, FileIcon, ShieldCheckIcon } from "./Icons";
import { useToast } from "./Toast";
import { API_URL, authHeaders, notifyIfSessionExpired, readableDetail } from "../api";
import { useAuth } from "../context/AuthContext";
import { useChat } from "../context/ChatContext";
import { copyText, downloadVerificationReport, turnVerificationInput } from "../utils/exportChat";
import { ChatMode } from "../types";

const MODE_OPTIONS: { value: ChatMode; label: string; hint: string }[] = [
  { value: "knowledge_base", label: "Knowledge Base", hint: "Use your uploaded documents." },
  { value: "general", label: "General", hint: "Use the assistant's general knowledge." },
  { value: "hybrid", label: "Hybrid", hint: "Combine documents with general knowledge." },
];

const MODE_LABELS: Record<ChatMode, string> = {
  knowledge_base: "Knowledge Base",
  general: "General",
  hybrid: "Hybrid",
};

export default function ChatWindow() {
  const { turns, busy, error, loadingHistory, send, streaming, mode, setMode, conversations, activeConversationId } = useChat();
  const { user } = useAuth();
  // Falls back to a generic label for a turn that just streamed in before
  // the new conversation's own title (the first ~60 chars of the question,
  // set optimistically -- see ChatContext's "meta" handler) has loaded into
  // `conversations`, or one that was never given a real title.
  const conversationTitle = conversations.find((c) => c.id === activeConversationId)?.title || "Proofline conversation";
  const { toast } = useToast();
  const [input, setInput] = useState("");
  const [attachment, setAttachment] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const turnsRef = useRef<HTMLDivElement | null>(null);
  const modeMenuRef = useRef<HTMLDivElement | null>(null);

  // Keep the transcript pinned to the latest turn instead of leaving the
  // user to scroll down manually after every answer.
  useEffect(() => {
    const node = turnsRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [turns, streaming]);

  // Close the mode dropdown on an outside click or Escape, same as any
  // other menu -- it shouldn't stay open once the user looks elsewhere.
  useEffect(() => {
    if (!modeMenuOpen) return;
    function handlePointerDown(event: MouseEvent) {
      if (modeMenuRef.current && !modeMenuRef.current.contains(event.target as Node)) {
        setModeMenuOpen(false);
      }
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") setModeMenuOpen(false);
    }
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [modeMenuOpen]);

  async function uploadFile(file: File) {
    setUploading(true);
    setAttachment(file.name);

    const form = new FormData();
    form.append("file", file);

    try {
      const response = await fetch(`${API_URL}/api/documents/upload`, {
        method: "POST",
        headers: authHeaders(),
        body: form,
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        notifyIfSessionExpired(response);
        throw new Error(readableDetail(data, response.status));
      }
      setAttachment(data.filename ?? file.name);
      toast(
        data.deduplicated
          ? `${data.filename} is already in your knowledge base.`
          : `${data.filename} is ready to use.`,
        "success",
      );
    } catch (err) {
      setAttachment(null);
      toast(err instanceof Error ? err.message : "Upload failed. Try again.", "error");
    } finally {
      setUploading(false);
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) void uploadFile(file);
  }

  async function copyAnswer(text: string) {
    const cleanText = text
      .replace(/\s*\[\d+\](?=\s*[,.;:!?)]|$)/g, "")
      .replace(/[ \t]{2,}/g, " ")
      .trim();
    const ok = await copyText(cleanText);
    toast(ok ? "Answer copied" : "Couldn't copy to the clipboard", ok ? "success" : "error");
  }

  async function handleSend() {
    const query = input.trim();
    if (!query || busy || uploading) return;
    const sentAttachment = attachment ?? undefined;
    setInput("");
    setAttachment(null);
    await send(query, sentAttachment);
  }

  return (
    <section className="chat-panel">
      <div className="turns" ref={turnsRef}>
        <div className="turns-inner">
          {loadingHistory && (
            <div className="empty-state">
              <p className="muted">Loading conversation…</p>
            </div>
          )}
          {!loadingHistory && turns.length === 0 && (
            <div className="empty-state">
              <div className="hero">
                <div className="brand-mark" style={{ margin: "0 auto 20px" }}>P</div>
                <h2 className="hero-title">{user ? `Hello, ${user.name.split(" ")[0]}` : "Hello"}</h2>
                <p className="hero-lede">Ask anything and get a clear, useful answer.</p>
              </div>
            </div>
          )}
          {!loadingHistory && turns.map((turn) => (
            <div className={`message ${turn.role === "user" ? "user" : "ai"}`} key={turn.id}>
              <div className="message-avatar">{turn.role === "user" ? "Y" : "P"}</div>
              <div className="message-body">
                <div className="message-label-row">
                  <div className="message-label">{turn.role === "user" ? "You" : "Proofline"}</div>
                  {/* Was previously hidden for "knowledge_base" specifically
                      (the default mode), so a turn answered in Knowledge
                      Base mode showed no mode tag at all next to its trust
                      badge, while General/Hybrid turns did -- inconsistent
                      since all three are equally valid answers to "what
                      mode answered this". Now every assistant turn with a
                      recorded mode shows its tag here. */}
                  {turn.role === "assistant" && turn.mode && (
                    <span className="badge mode-tag">{MODE_LABELS[turn.mode]}</span>
                  )}
                  {turn.role === "assistant" && turn.score !== undefined && (
                    <TrustBadge verified={turn.verified ?? false} score={turn.score} compact />
                  )}
                </div>
              <div className="message-bubble">
                  {turn.attachment && (
                    <div className="message-attachment">
                      <span className="attachment-glyph" aria-hidden="true">↗</span>
                      <span>{turn.attachment}</span>
                    </div>
                  )}
                  <AnswerText content={turn.content} citations={turn.citations} showCitations={false} />
                </div>
                {turn.role === "assistant" && turn.content && (
                  <div className="message-actions">
                    <button type="button" className="text-button" onClick={() => void copyAnswer(turn.content)} aria-label="Copy answer">
                      <CopyIcon /> Copy
                    </button>
                    <button
                      type="button"
                      className="text-button"
                      onClick={() => downloadVerificationReport(turnVerificationInput(conversationTitle, turns, turn))}
                      aria-label="Download verification report"
                    >
                      <ShieldCheckIcon /> Verify
                    </button>
                  </div>
                )}
              </div>
            </div>
          ))}
          {/* Rendered as the last item of the same scrollable list the real
              turns live in (not a sibling below `.turns`) so the in-progress
              answer appears exactly where the finished turn will land a
              moment later -- previously this lived outside `.turns`, in the
              gap between the scroll container and the composer, which is
              why the preview text used to show up in its own detached area
              and then visibly jump into place once the real turn replaced
              it. Same message-label-row shell as a finished turn, minus the
              trust badge and citation-badge substitution, since neither the
              groundedness score nor citation-matched text exists until the
              full answer is graded. */}
          {busy && streaming?.text && (
            <div className="message ai streaming-turn">
              <div className="message-avatar">P</div>
              <div className="message-body">
                <div className="message-label-row">
                  <div className="message-label">Proofline</div>
                </div>
                <div className="message-bubble">
                  {streaming.text}
                  <span className="streaming-cursor" aria-hidden="true" />
                </div>
              </div>
            </div>
          )}
          {error && <div className="badge warn" role="alert">{error}</div>}
        </div>
      </div>
      <div className="composer">
        <div className="composer-stack">
        <div className="composer-bar">
          {attachment && (
            <div className="composer-attachment-row">
              <div className={`attachment-card${uploading ? " uploading" : ""}`}>
                <button
                  type="button"
                  className="attachment-card-remove"
                  onClick={() => setAttachment(null)}
                  disabled={uploading}
                  aria-label="Remove attachment"
                >
                  <CloseIcon />
                </button>
                <span className="attachment-card-icon" aria-hidden="true">
                  {uploading ? <span className="attachment-card-spinner" /> : <FileIcon />}
                </span>
                <span className="attachment-card-name">{attachment}</span>
              </div>
            </div>
          )}
          <div className="composer-input-row">
            <input
              ref={fileInputRef}
              className="file-input"
              type="file"
              accept=".pdf,.txt,.md,.csv,image/*"
              onChange={handleFileChange}
              aria-label="Attach a file"
            />
            <button
              className="attach-button"
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy || uploading}
              aria-label="Attach a file"
              title="Attach a file"
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 5v14M5 12h14" />
              </svg>
            </button>
            <input
              className="composer-field"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              // isComposing: with an IME (Hindi, Tamil, Japanese...) Enter confirms a candidate;
              // it must not also send the half-typed message.
              onKeyDown={(event) => { if (event.key === "Enter" && !event.nativeEvent.isComposing) void handleSend(); }}
              placeholder="Message Proofline..."
              aria-label="Ask a question about your knowledge base"
              disabled={busy}
            />
            <button
              className="send-button"
              type="button"
              onClick={() => void handleSend()}
              disabled={busy || uploading || !input.trim()}
              aria-label={busy ? "Proofline is thinking" : "Send message"}
              title={busy ? "Proofline is thinking" : "Send message"}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 19V5" />
                <path d="m5 12 7-7 7 7" />
              </svg>
            </button>
          </div>
        </div>
        <div className="mode-selector" ref={modeMenuRef}>
          <button
            type="button"
            className="mode-trigger"
            aria-haspopup="listbox"
            aria-expanded={modeMenuOpen}
            aria-label={`Chat mode: ${MODE_LABELS[mode]}`}
            title={MODE_OPTIONS.find((option) => option.value === mode)?.hint}
            onClick={() => setModeMenuOpen((value) => !value)}
            disabled={busy}
          >
            {MODE_LABELS[mode]}
            <svg className="mode-trigger-chevron" viewBox="0 0 12 12" aria-hidden="true">
              <path d="M2.5 4.5 6 8l3.5-3.5" />
            </svg>
          </button>
          {modeMenuOpen && (
            <>
              <div className="mode-sheet-backdrop" onClick={() => setModeMenuOpen(false)} aria-hidden="true" />
              <div className="mode-sheet" role="listbox" aria-label="Chat mode">
                <div className="mode-sheet-handle" aria-hidden="true" />
                {MODE_OPTIONS.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    role="option"
                    aria-selected={mode === option.value}
                    className={`mode-sheet-item${mode === option.value ? " active" : ""}`}
                    onClick={() => {
                      setMode(option.value);
                      setModeMenuOpen(false);
                    }}
                  >
                    <span className="mode-sheet-item-text">
                      <span className="mode-sheet-item-label">{option.label}</span>
                      <span className="mode-sheet-item-hint">{option.hint}</span>
                    </span>
                    {mode === option.value && (
                      <svg className="mode-sheet-check" viewBox="0 0 20 20" aria-hidden="true">
                        <path d="M4 10.5l4 4 8-9" stroke="currentColor" strokeWidth="1.8" fill="none" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    )}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
        </div>
      </div>
    </section>
  );
}
