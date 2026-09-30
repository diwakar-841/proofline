import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import RenameDialog from "../components/RenameDialog";
import { ClockIcon, CloseIcon, SearchIcon } from "../components/Icons";
import RunCard from "../components/runs/RunCard";
import RunDetail from "../components/runs/RunDetail";
import { apiGet } from "../api";
import { useChat } from "../context/ChatContext";
import { useConversationActions } from "../hooks/useConversationActions";
import { Message } from "../types";
import { plural, relativeTime } from "../utils/format";

export default function History() {
  const { conversations, conversationsError, conversationsLoaded, refreshConversations, selectConversation, busy, activeConversationId } = useChat();
  const navigate = useNavigate();
  // The open run lives in the URL (?run=<id>): it can be linked to, and the
  // phone's Back button returns from a run to the list instead of leaving the page.
  const [params, setParams] = useSearchParams();
  const selectedId = params.get("run");
  const [messages, setMessages] = useState<Message[]>([]);
  const [detailError, setDetailError] = useState("");
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [query, setQuery] = useState("");

  const actions = useConversationActions({
    onDeleted: (id) => {
      if (id === selectedId) setParams({}, { replace: true });
    },
  });

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations]);

  const selected = useMemo(() => conversations.find((c) => c.id === selectedId) ?? null, [conversations, selectedId]);

  // A link to a run that no longer exists (deleted elsewhere): drop it from the URL.
  useEffect(() => {
    if (selectedId && conversationsLoaded && !conversationsError && !selected) setParams({}, { replace: true });
  }, [selectedId, conversationsLoaded, conversationsError, selected, setParams]);

  useEffect(() => {
    if (!selectedId) {
      setMessages([]);
      return;
    }
    // Ignore a response that arrives after the user already picked another run
    // (responses can complete out of order), or after leaving the page.
    let cancelled = false;
    setLoadingDetail(true);
    setDetailError("");
    setMessages([]);
    apiGet<Message[]>(`/api/chat/conversations/${selectedId}/messages`)
      .then((data) => { if (!cancelled) setMessages(data); })
      .catch((err) => { if (!cancelled) setDetailError(err instanceof Error ? err.message : "Unable to load this run."); })
      .finally(() => { if (!cancelled) setLoadingDetail(false); });
    return () => { cancelled = true; };
  }, [selectedId]);

  // One quiet line under the search box: how many runs, how many distinct files
  // they cite, and when the latest one happened. Per-answer trust lives on each card.
  const summary = useMemo(() => {
    const sources = new Set<string>();
    let latest = 0;
    for (const c of conversations) {
      c.sources?.forEach((source) => sources.add(source));
      const created = Date.parse(c.created_at);
      if (!Number.isNaN(created) && created > latest) latest = created;
    }
    return { sources: sources.size, latest };
  }, [conversations]);

  const term = query.trim().toLowerCase();
  const visible = useMemo(
    () =>
      conversations.filter(
        (c) => !term || c.title.toLowerCase().includes(term) || (c.sources ?? []).some((source) => source.toLowerCase().includes(term)),
      ),
    [conversations, term],
  );

  const renaming = conversations.find((c) => c.id === actions.renamingId) ?? null;
  const listLoading = !conversationsLoaded && !conversationsError;
  // selectConversation() itself already refuses to switch while an answer is
  // still streaming elsewhere (see ChatContext) -- this only stops "Open in
  // chat" from navigating to "/" over a switch that silently didn't happen,
  // which used to land the user back on whichever conversation was already
  // active mid-stream with no explanation for why the run they clicked
  // didn't open.
  const openChatDisabled = busy && selected?.id !== activeConversationId;

  function openChat(id: string) {
    if (busy && id !== activeConversationId) return;
    selectConversation(id);
    navigate("/");
  }

  return (
    <div className={`page runs-page${selected ? " detail-open" : ""}`}>
      <div className="page-header">
        <div>
          <div className="eyebrow">Audit trail</div>
          <h2>Runs</h2>
          <p className="lede">Every question, the evidence behind each answer, and how it was verified.</p>
        </div>
      </div>

      <div className={`runs-shell${selected ? " detail-open" : ""}`}>
        <div className="runs-list-col">
          <div className="runs-toolbar">
            <label className="kb-search runs-search">
              <SearchIcon />
              <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search runs or sources" aria-label="Search runs" />
              {query && (
                <button type="button" className="kb-search-close" onClick={() => setQuery("")} aria-label="Clear search"><CloseIcon /></button>
              )}
            </label>
            {conversations.length > 0 && (
              <p className="runs-summary" aria-live="polite">
                {term ? (
                  <span>{visible.length} of {plural(conversations.length, "run")} match</span>
                ) : (
                  <>
                    <span>{plural(conversations.length, "run")}</span>
                    {summary.sources > 0 && <span>{plural(summary.sources, "source")} cited</span>}
                    {summary.latest > 0 && <span>Last run {relativeTime(new Date(summary.latest).toISOString())}</span>}
                  </>
                )}
              </p>
            )}
          </div>

          <div className="runs-list">
            {conversationsError && <p className="badge warn" role="alert">{conversationsError}</p>}

            {listLoading && [0, 1, 2, 3].map((i) => (
              <div className="run-card run-card-skeleton" key={i} aria-hidden="true">
                <span className="skeleton skeleton-chip" /><span className="skeleton skeleton-line" /><span className="skeleton skeleton-line short" />
              </div>
            ))}

            {conversationsLoaded && !conversationsError && conversations.length === 0 && (
              <div className="empty-card">
                <span className="empty-icon"><ClockIcon /></span>
                <strong>No runs yet</strong>
                <p>Ask a question and its evidence trail will appear here.</p>
                <button type="button" className="btn btn-primary btn-sm" onClick={() => navigate("/")}>Start a chat</button>
              </div>
            )}

            {conversations.length > 0 && visible.length === 0 && (
              <div className="empty-card">
                <span className="empty-icon"><SearchIcon /></span>
                <strong>No runs match</strong>
                <p>Try a different search.</p>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setQuery("")}>Clear search</button>
              </div>
            )}

            {visible.map((conversation) => (
              <RunCard
                key={conversation.id}
                conversation={conversation}
                selected={conversation.id === selectedId}
                onSelect={() => setParams({ run: conversation.id })}
                actions={actions}
              />
            ))}
          </div>
        </div>

        <div className="runs-detail-col">
          {selected ? (
            <RunDetail
              conversation={selected}
              messages={messages}
              loading={loadingDetail}
              error={detailError}
              actions={actions}
              onBack={() => setParams({})}
              onOpenChat={() => openChat(selected.id)}
              openChatDisabled={openChatDisabled}
            />
          ) : (
            <div className="runs-placeholder">
              <span className="empty-icon"><ClockIcon /></span>
              <strong>Select a run</strong>
              <p>Inspect its sources, the SQL that ran, and every self-correction step.</p>
            </div>
          )}
        </div>
      </div>

      <RenameDialog
        open={renaming !== null}
        initial={renaming?.title ?? ""}
        onSave={(value) => { if (renaming) void actions.commitRename(renaming.id, value); }}
        onCancel={actions.cancelRename}
      />
      {actions.dialog}
    </div>
  );
}
