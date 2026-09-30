import {
  ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import { ChatMode, Conversation, Message, Turn, WsEvent } from "../types";
import { apiGet, apiSend, websocketProtocols, websocketUrl } from "../api";
import { useAuth } from "./AuthContext";

const ACTIVE_CONVERSATION_KEY = "proofline.active_conversation_id";
const CHAT_MODE_KEY = "proofline.chat_mode";

export interface StreamingAnswer {
  text: string;
  phase: "draft" | "repair";
}

interface ChatContextValue {
  conversations: Conversation[];
  conversationsError: string;
  /** False until the first list request has finished (success or failure). */
  conversationsLoaded: boolean;
  activeConversationId: string | null;
  turns: Turn[];
  trace: { node: string; detail: string }[];
  busy: boolean;
  error: string;
  loadingHistory: boolean;
  streaming: StreamingAnswer | null;
  mode: ChatMode;
  setMode: (mode: ChatMode) => void;
  send: (query: string, attachment?: string) => Promise<void>;
  newChat: () => void;
  selectConversation: (id: string) => void;
  refreshConversations: () => void;
  /** Each returns true on success; the list is updated optimistically and rolled back on failure. */
  renameConversation: (id: string, title: string) => Promise<boolean>;
  setPinned: (id: string, pinned: boolean) => Promise<boolean>;
  deleteConversation: (id: string) => Promise<boolean>;
}

const ChatContext = createContext<ChatContextValue | null>(null);

/** Pinned chats first, then newest first -- the same order the server returns. */
function sortConversations(list: Conversation[]): Conversation[] {
  return [...list].sort(
    (a, b) => Number(!!b.pinned) - Number(!!a.pinned) || +new Date(b.created_at) - +new Date(a.created_at),
  );
}

function readStoredConversationId(): string | null {
  try {
    return localStorage.getItem(ACTIVE_CONVERSATION_KEY);
  } catch {
    return null;
  }
}

function writeStoredConversationId(id: string | null) {
  try {
    if (id) localStorage.setItem(ACTIVE_CONVERSATION_KEY, id);
    else localStorage.removeItem(ACTIVE_CONVERSATION_KEY);
  } catch {
    // Storage can be unavailable (private browsing, quota) — persistence
    // within this tab session still works via React state either way.
  }
}

function readStoredMode(): ChatMode {
  try {
    const stored = localStorage.getItem(CHAT_MODE_KEY);
    if (stored === "general" || stored === "knowledge_base" || stored === "hybrid") return stored;
  } catch {
    // Fall through to the default below.
  }
  return "knowledge_base";
}

function writeStoredMode(mode: ChatMode) {
  try {
    localStorage.setItem(CHAT_MODE_KEY, mode);
  } catch {
    // Storage can be unavailable — the choice still holds for this tab
    // session via React state either way.
  }
}

export function ChatProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationsError, setConversationsError] = useState("");
  const [conversationsLoaded, setConversationsLoaded] = useState(false);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(() => readStoredConversationId());
  const [turns, setTurns] = useState<Turn[]>([]);
  const [trace, setTrace] = useState<{ node: string; detail: string }[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [streaming, setStreaming] = useState<StreamingAnswer | null>(null);
  const [mode, setModeState] = useState<ChatMode>(() => readStoredMode());

  function setMode(next: ChatMode) {
    setModeState(next);
    writeStoredMode(next);
  }

  const wsRef = useRef<WebSocket | null>(null);
  const nextTurnId = useRef(0);

  const refreshConversations = useCallback(() => {
    apiGet<Conversation[]>("/api/chat/conversations")
      .then((data) => { setConversations(data); setConversationsError(""); })
      .catch((err) => setConversationsError(err instanceof Error ? err.message : "Unable to load chat history."))
      .finally(() => setConversationsLoaded(true));
  }, []);

  // Runs on mount AND whenever the signed-in account changes (login, logout,
  // switching accounts in the same tab). Everything held here -- the open
  // socket (its URL carries the previous account's session token), the chat
  // list, the turns on screen -- belongs to one account, so it is discarded
  // rather than shown to, or acted on behalf of, the next one.
  useEffect(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setTurns([]);
    setTrace([]);
    setError("");
    setStreaming(null);
    setBusy(false);
    setConversations([]);
    setConversationsError("");
    setConversationsLoaded(false);
    if (!userId) {
      setActiveConversationId(null);
      writeStoredConversationId(null);
      return;
    }
    // Load the conversation list, and -- if a chat was left open the last time
    // the app was used -- hydrate its messages so a full page refresh doesn't
    // lose the conversation.
    refreshConversations();
    const storedId = readStoredConversationId();
    if (storedId) hydrateConversation(storedId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [userId]);

  useEffect(() => () => wsRef.current?.close(), []);

  function hydrateConversation(id: string) {
    setLoadingHistory(true);
    setError("");
    apiGet<Message[]>(`/api/chat/conversations/${id}/messages`)
      .then((messages) => {
        setTurns(messages.map((message) => ({
          id: message.id,
          role: message.role,
          content: message.content,
          citations: message.citations,
          correctionTrace: message.correction_trace,
          claims: message.claims,
          // `??` folds both `null` (pre-migration rows, user turns) and
          // `undefined` down to "no badge" -- see Turn's score/verified
          // and TrustBadge, which only render once score is defined.
          score: message.groundedness_score ?? undefined,
          verified: message.verified ?? undefined,
          // Without this, every hydrated turn's mode came back `undefined`
          // (Turn.mode has no default), so ChatWindow's mode badge --
          // correct for a turn that just streamed in live -- silently
          // vanished the moment that same turn was reloaded from history
          // or the page was refreshed. See types.ts's Message.mode.
          mode: message.mode ?? undefined,
          confidence: message.confidence_breakdown ?? undefined,
          arbitration: message.arbitration ?? undefined,
          // Without this, a predictive-modeling turn's structured verdict
          // (target/value/probability/drivers) came back `undefined` on
          // every reload -- see types.ts's Message.predicted_outcome and
          // migrations/versions/0011_message_predicted_outcome.py.
          predictedOutcome: message.predicted_outcome ?? undefined,
        })));
        setActiveConversationId(id);
        writeStoredConversationId(id);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Unable to load this conversation.");
        // A stale/removed id shouldn't keep failing on every future load.
        writeStoredConversationId(null);
        setActiveConversationId(null);
      })
      .finally(() => setLoadingHistory(false));
  }

  function selectConversation(id: string) {
    if (id === activeConversationId) return;
    // `turns`/`trace`/`streaming`/`busy` are one global set of state, not
    // scoped per conversation -- they describe whatever the socket in
    // `wsRef` is doing right now. If a query is still in flight (`busy`),
    // its `ws.onmessage` handler (set up in `send` below) is still live and
    // will keep applying "step"/"token"/"final" events to `turns` no matter
    // what those arrays get reset to here: switching away mid-answer used
    // to make the in-flight answer to the OLD conversation's question
    // silently get appended to the NEWLY selected conversation's turn list
    // once it arrived (it was still correctly recorded server-side under
    // the original conversation -- only the live view was wrong, until the
    // next reload or re-select re-fetched the true history). Blocking the
    // switch while busy avoids that mismatch entirely, the same way `send`
    // already no-ops while busy instead of queuing a second in-flight
    // request.
    if (busy) return;
    setTurns([]);
    setTrace([]);
    setStreaming(null);
    hydrateConversation(id);
  }

  async function renameConversation(id: string, title: string): Promise<boolean> {
    const previous = conversations;
    setConversations((current) => current.map((c) => (c.id === id ? { ...c, title } : c)));
    try {
      await apiSend("PATCH", `/api/chat/conversations/${id}`, { title });
      return true;
    } catch {
      setConversations(previous);
      return false;
    }
  }

  async function setPinned(id: string, pinned: boolean): Promise<boolean> {
    const previous = conversations;
    setConversations((current) => sortConversations(current.map((c) => (c.id === id ? { ...c, pinned } : c))));
    try {
      await apiSend("PATCH", `/api/chat/conversations/${id}`, { pinned });
      return true;
    } catch {
      setConversations(previous);
      return false;
    }
  }

  async function deleteConversation(id: string): Promise<boolean> {
    // Deleting the conversation a query is still in flight for would pull
    // the rug out from under that request (its answer has nowhere valid to
    // be recorded) -- same reasoning as the `busy` guards on
    // selectConversation/newChat below.
    if (id === activeConversationId && busy) return false;
    try {
      await apiSend("DELETE", `/api/chat/conversations/${id}`);
    } catch {
      return false;
    }
    setConversations((current) => current.filter((c) => c.id !== id));
    // Deleting the chat that is open leaves nothing to show: start a fresh one.
    if (id === activeConversationId) newChat();
    return true;
  }

  function newChat() {
    // See selectConversation's comment above -- leaving mid-answer would
    // misdirect the in-flight response's live rendering the same way.
    if (busy) return;
    setActiveConversationId(null);
    writeStoredConversationId(null);
    setTurns([]);
    setTrace([]);
    setError("");
    setStreaming(null);
  }

  function ensureSocket(): Promise<WebSocket> {
    return new Promise((resolve, reject) => {
      const current = wsRef.current;
      if (current?.readyState === WebSocket.OPEN) return resolve(current);
      if (current?.readyState === WebSocket.CONNECTING) {
        current.addEventListener("open", () => resolve(current), { once: true });
        current.addEventListener("error", () => reject(new Error("Unable to connect to the pipeline.")), { once: true });
        return;
      }

      // Built per connection: the URL carries the current session token.
      const ws = new WebSocket(websocketUrl(), websocketProtocols());
      let settled = false;
      ws.onopen = () => { settled = true; wsRef.current = ws; resolve(ws); };
      ws.onerror = () => {
        if (settled) return;
        settled = true;
        reject(new Error("Unable to connect to the pipeline."));
      };
      // A server-side auth rejection or dropped connection closes the socket
      // without ever firing onerror in some browsers — without this handler
      // the request would hang indefinitely with the composer stuck on
      // "Thinking".
      ws.onclose = (event) => {
        if (settled) return;
        settled = true;
        reject(new Error(event.code === 1008 ? "Authentication is required to reach the pipeline." : "The pipeline connection closed unexpectedly."));
      };
    });
  }

  async function send(query: string, attachment?: string) {
    if (!query.trim() || busy) return;
    const wasNewConversation = activeConversationId === null;

    setTurns((current) => [...current, {
      id: `local-${nextTurnId.current++}`,
      role: "user",
      content: query,
      attachment,
    }]);
    setTrace([]);
    setError("");
    setStreaming(null);
    setBusy(true);

    try {
      const ws = await ensureSocket();
      ws.onmessage = (event) => {
        const data: WsEvent = JSON.parse(event.data);
        if (data.type === "meta") {
          if (wasNewConversation) {
            setActiveConversationId(data.conversation_id);
            writeStoredConversationId(data.conversation_id);
            setConversations((current) => {
              if (current.some((c) => c.id === data.conversation_id)) return current;
              return sortConversations([{ id: data.conversation_id, title: query.slice(0, 60), created_at: new Date().toISOString() }, ...current]);
            });
          }
        }
        if (data.type === "step") {
          setTrace((current) => [...current, { node: data.node, detail: data.detail }]);
        }
        if (data.type === "token") {
          setStreaming((current) => {
            // A "repair" event is a full self-correction rewrite, never a
            // continuation of the draft the user was just watching stream
            // in -- starting a fresh buffer avoids silently appending the
            // revised text after the (possibly now-contradicted) draft.
            if (!current || current.phase !== data.phase) {
              return { text: data.text, phase: data.phase };
            }
            return { text: current.text + data.text, phase: data.phase };
          });
        }
        if (data.type === "error") {
          setError(data.message);
          setStreaming(null);
          setBusy(false);
          if (data.code === "conversation_gone") {
            // This turn's conversation was deleted -- from some other tab,
            // device, or session -- while the pipeline was still running
            // for it (see types.ts's WsErrorEvent.code), so there's no
            // conversation left to return to: the user's just-sent message
            // lives only in this now-stale `turns` array, not in any real
            // conversation anymore. Staying on it would leave the composer
            // permanently stuck on a dead conversation_id (any further
            // message would hit the exact same error). Resetting to a
            // fresh chat is the same shape as newChat() below, inlined
            // because newChat() itself refuses to run while busy, and
            // setBusy(false) just above hasn't taken effect within this
            // same synchronous handler yet.
            setActiveConversationId(null);
            writeStoredConversationId(null);
            setTurns([]);
            setTrace([]);
            refreshConversations();
          }
        }
        if (data.type === "final") {
          setTurns((current) => [...current, {
            id: `local-${nextTurnId.current++}`,
            role: "assistant",
            content: data.answer,
            citations: data.citations,
            verified: data.verified,
            score: data.groundedness_score,
            claimCoverage: data.claim_coverage,
            corrections: data.correction_count,
            modelCalls: data.model_calls,
            claims: data.claims,
            mode: data.mode,
            confidence: data.confidence,
            arbitration: data.arbitration,
            predictedOutcome: data.predicted_outcome,
            // Same steps carried in the "final" payload's `trace` field,
            // which a hydrated turn gets from the stored
            // `correction_trace` column (see hydrateConversation above).
            // This was left unset here, so a turn that just streamed in
            // rendered with no "Correction trace" panel at all -- it only
            // showed up once the conversation was reloaded from history,
            // which read the same steps back off the row instead.
            correctionTrace: data.trace,
          }]);
          setTrace(data.trace);
          setStreaming(null);
          setBusy(false);
        }
      };
      // If the connection drops mid-answer, surface it instead of leaving
      // the UI stuck showing "Thinking" with no explanation.
      ws.onclose = () => {
        setBusy((wasBusy) => {
          if (wasBusy) setError("The connection closed before an answer arrived. Try sending again.");
          return false;
        });
        setStreaming(null);
      };
      ws.send(JSON.stringify({ query, conversation_id: activeConversationId, mode }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "The pipeline is unavailable.");
      setStreaming(null);
      setBusy(false);
    }
  }

  const value: ChatContextValue = {
    conversations,
    conversationsError,
    conversationsLoaded,
    activeConversationId,
    turns,
    trace,
    busy,
    error,
    loadingHistory,
    streaming,
    mode,
    setMode,
    send,
    newChat,
    selectConversation,
    refreshConversations,
    renameConversation,
    setPinned,
    deleteConversation,
  };

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
}

export function useChat(): ChatContextValue {
  const ctx = useContext(ChatContext);
  if (!ctx) throw new Error("useChat must be used within a ChatProvider");
  return ctx;
}
