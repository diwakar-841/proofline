import { useMemo } from "react";
import AgentActivityPanel from "../AgentActivityPanel";
import AnswerText from "../AnswerText";
import CitationBadge from "../CitationBadge";
import ChatMenu from "../ChatMenu";
import ClaimVerificationPanel from "../ClaimVerificationPanel";
import { ChatIcon, ChevronLeftIcon, DownloadIcon, MODALITY_LABEL, Modality, ModalityIcon, ShieldCheckIcon } from "../Icons";
import TrustBadge from "../TrustBadge";
import SqlDropdown from "./SqlDropdown";
import { runStatus } from "./runStatus";
import { ConversationActions } from "../../hooks/useConversationActions";
import { Conversation, Message } from "../../types";
import { clock, fullDate, percent, plural } from "../../utils/format";
import { downloadVerificationReport, messageVerificationInput } from "../../utils/exportChat";

interface RunDetailProps {
  conversation: Conversation;
  messages: Message[];
  loading: boolean;
  error: string;
  actions: ConversationActions;
  onBack: () => void;
  onOpenChat: () => void;
  /** True while a *different* conversation still has an answer streaming
   * (see History.tsx) -- switching would be silently refused, so the
   * button is disabled instead of looking like it did nothing. */
  openChatDisabled?: boolean;
}

/** The distinct SQL statements one answer executed (carried on its "structured" citations). */
function messageSql(message: Message): string[] {
  const queries: string[] = [];
  for (const citation of message.citations ?? []) {
    if (citation.sql && !queries.includes(citation.sql)) queries.push(citation.sql);
  }
  return queries;
}

/** Trace steps that are real corrections. The stored trace also lists every
 * ordinary step (retrieve, grade, generate), so its length is not a count of
 * corrections. Keep in sync with CORRECTION_NODES in backend/app/api/routes_chat.py. */
const CORRECTION_NODES = new Set(["transform_query", "repair_answer", "sql_repair", "predict_repair"]);

/** Everything a run's stored messages say about its evidence, computed client-side. */
function summarize(messages: Message[]) {
  const modalities: Partial<Record<Modality, number>> = {};
  const sources = new Map<string, { modality: Modality | null; count: number }>();
  let citations = 0;
  let corrections = 0;
  let verified = 0;
  let answers = 0;
  const scores: number[] = [];
  for (const message of messages) {
    if (message.role !== "assistant") continue;
    answers += 1;
    corrections += (message.correction_trace ?? []).filter((step) => CORRECTION_NODES.has(step.node)).length;
    if (message.verified) verified += 1;
    if (message.groundedness_score !== null && message.groundedness_score !== undefined) scores.push(message.groundedness_score);
    for (const citation of message.citations ?? []) {
      citations += 1;
      if (citation.modality) modalities[citation.modality] = (modalities[citation.modality] ?? 0) + 1;
      if (citation.source) {
        const entry = sources.get(citation.source) ?? { modality: citation.modality, count: 0 };
        entry.count += 1;
        sources.set(citation.source, entry);
      }
    }
  }
  const average = scores.length ? scores.reduce((sum, value) => sum + value, 0) / scores.length : null;
  return { modalities, sources: [...sources.entries()], citations, corrections, verified, answers, average };
}

export default function RunDetail({ conversation, messages, loading, error, actions, onBack, onOpenChat, openChatDisabled }: RunDetailProps) {
  const summary = useMemo(() => summarize(messages), [messages]);
  const status = runStatus(conversation);
  const title = conversation.title || "New conversation";
  const evidenceTypes = Object.keys(summary.modalities).length;

  return (
    <div className="run-detail">
      <div className="run-detail-bar">
        <button type="button" className="icon-button run-back" onClick={onBack} aria-label="Back to all runs">
          <ChevronLeftIcon />
        </button>
        <div className="run-detail-heading">
          <h3>{title}</h3>
          <span>{fullDate(conversation.created_at)} · {plural(conversation.message_count ?? messages.length, "turn")}</span>
        </div>
        <ChatMenu
          label={title}
          pinned={!!conversation.pinned}
          onRename={() => actions.startRename(conversation.id)}
          onTogglePin={() => void actions.togglePin(conversation)}
          onExport={() => void actions.exportChat(conversation)}
          onDelete={() => actions.askDelete(conversation)}
        />
      </div>

      <div className="run-detail-actions">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          onClick={onOpenChat}
          disabled={openChatDisabled}
          title={openChatDisabled ? "Wait for the current answer to finish" : undefined}
        >
          <ChatIcon /> Open in chat
        </button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => void actions.exportChat(conversation)}><DownloadIcon /> Export</button>
      </div>

      {loading && (
        <div className="run-skeleton" aria-busy="true" aria-label="Loading run">
          <div className="skeleton-row">{[0, 1, 2, 3].map((i) => <span className="skeleton skeleton-tile" key={i} />)}</div>
          <span className="skeleton skeleton-line" /><span className="skeleton skeleton-line short" /><span className="skeleton skeleton-block" />
        </div>
      )}
      {error && <p className="badge warn" role="alert">{error}</p>}
      {!loading && !error && messages.length === 0 && <p className="muted">This run has no recorded messages.</p>}

      {!loading && !error && messages.length > 0 && (
        <>
          <div className="run-stats">
            <div className="stat-tile"><strong>{summary.citations}</strong><span>Sources cited</span></div>
            <div className="stat-tile"><strong className={summary.corrections ? "tone-lime" : ""}>{summary.corrections}</strong><span>Correction steps</span></div>
            <div className="stat-tile"><strong>{evidenceTypes}</strong><span>Evidence types</span></div>
            <div className={`stat-tile stat-tile-${status.kind}`}>
              <strong>{percent(summary.average)}</strong>
              <span>{summary.answers ? `${summary.verified}/${summary.answers} verified` : "Avg trust"}</span>
            </div>
          </div>

          {summary.sources.length > 0 && (
            <section className="run-section">
              <h4 className="rail-label">Sources used</h4>
              <ul className="source-list">
                {summary.sources.map(([name, info]) => (
                  <li key={name}>
                    <span className="source-icon"><ModalityIcon modality={info.modality ?? "text"} /></span>
                    <span className="source-name">{name}</span>
                    <span className="source-meta">{MODALITY_LABEL[info.modality ?? "text"]} · ×{info.count}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <section className="run-section">
            <h4 className="rail-label">Conversation</h4>
            {messages.map((message) => (
              <div className={`message ${message.role === "user" ? "user" : "ai"}`} key={message.id}>
                <div className="message-avatar">{message.role === "user" ? "Y" : "P"}</div>
                <div className="message-body">
                  <div className="message-label-row">
                    <div className="message-label">{message.role === "user" ? "You" : "Proofline"} · {clock(message.created_at)}</div>
                    {message.role === "assistant" && message.groundedness_score !== null && message.groundedness_score !== undefined && (
                      <TrustBadge
                        verified={message.verified ?? false}
                        score={message.groundedness_score}
                        confidence={message.confidence_breakdown ?? undefined}
                        arbitration={message.arbitration ?? undefined}
                      />
                    )}
                  </div>
                  <div className="message-bubble">
                    <AnswerText content={message.content} citations={message.citations} />
                    {message.citations?.length ? (
                      <div className="citation-row">
                        <span>Sources</span>
                        {message.citations.map((citation) => <CitationBadge key={citation.index} citation={citation} />)}
                      </div>
                    ) : null}
                    {message.claims?.length ? <ClaimVerificationPanel claims={message.claims} /> : null}
                  </div>
                  {message.role === "assistant" && message.content && (
                    <div className="message-actions">
                      <button
                        type="button"
                        className="text-button"
                        onClick={() => downloadVerificationReport(messageVerificationInput(title, messages, message))}
                      >
                        <ShieldCheckIcon /> Verification report
                      </button>
                    </div>
                  )}
                  {message.role === "assistant" && <SqlDropdown queries={messageSql(message)} />}
                  {message.correction_trace?.length ? (
                    <div className="run-trace"><AgentActivityPanel steps={message.correction_trace} live={false} /></div>
                  ) : null}
                </div>
              </div>
            ))}
          </section>
        </>
      )}
    </div>
  );
}
