import ChatMenu from "../ChatMenu";
import { AlertIcon, MODALITY_LABEL, Modality, ModalityIcon, PinIcon, RefreshIcon, ShieldCheckIcon } from "../Icons";
import TrustMeter from "./TrustMeter";
import { runStatus } from "./runStatus";
import { ConversationActions } from "../../hooks/useConversationActions";
import { Conversation } from "../../types";
import { plural, relativeTime } from "../../utils/format";

interface RunCardProps {
  conversation: Conversation;
  selected: boolean;
  onSelect: () => void;
  actions: ConversationActions;
}

export default function RunCard({ conversation, selected, onSelect, actions }: RunCardProps) {
  const status = runStatus(conversation);
  const modalities = Object.entries(conversation.modalities ?? {}) as [Modality, number][];
  const title = conversation.title || "New conversation";
  const turns = conversation.message_count ?? 0;
  const sources = conversation.sources?.length ?? 0;

  return (
    <article className={`run-card run-card-${status.kind}${selected ? " selected" : ""}`}>
      <button type="button" className="run-card-main" onClick={onSelect} aria-current={selected ? "true" : undefined}>
        <span className="run-card-top">
          <span className={`status-chip status-${status.kind}`}>
            {status.kind === "verified" && <ShieldCheckIcon />}
            {status.kind === "unverified" && <AlertIcon />}
            {status.label}
          </span>
          {conversation.pinned && <PinIcon filled className="run-card-pin" />}
          <span className="run-card-when">{relativeTime(conversation.created_at)}</span>
        </span>

        <span className="run-card-title">{title}</span>

        <span className="run-card-badges">
          {!!conversation.correction_steps && (
            <span className="mini-chip mini-chip-lime" title="Self-correction steps taken">
              <RefreshIcon /> {plural(conversation.correction_steps, "correction")}
            </span>
          )}
          {conversation.used_structured_query && <span className="mini-chip mini-chip-blue" title="Answered by querying a table directly">SQL</span>}
          {modalities.map(([modality, count]) => (
            <span className="mini-chip" key={modality} title={`${count} ${MODALITY_LABEL[modality]} citation${count === 1 ? "" : "s"}`}>
              <ModalityIcon modality={modality} /> {count}
            </span>
          ))}
        </span>

        <span className="run-card-foot">
          <span className="run-card-meta">
            {plural(turns, "turn")} · {plural(sources, "source")}
          </span>
          {status.kind !== "unscored" && <TrustMeter score={conversation.avg_groundedness} tone={status.kind} />}
        </span>
      </button>
      <ChatMenu
        className="run-card-menu"
        label={title}
        pinned={!!conversation.pinned}
        onRename={() => actions.startRename(conversation.id)}
        onTogglePin={() => void actions.togglePin(conversation)}
        onExport={() => void actions.exportChat(conversation)}
        onDelete={() => actions.askDelete(conversation)}
      />
    </article>
  );
}
