import { useState } from "react";
import ConfirmDialog from "../components/ConfirmDialog";
import { useToast } from "../components/Toast";
import { useChat } from "../context/ChatContext";
import { Conversation } from "../types";
import { exportConversation } from "../utils/exportChat";

/**
 * Rename / pin / export / delete for a chat, with toasts and the delete
 * confirmation. Shared by the side drawer and the Runs page so both behave
 * identically and stay in sync (they read the same list from ChatContext).
 *
 * Render the returned `dialog` once in the calling component.
 */
export function useConversationActions(options?: { onDeleted?: (id: string) => void }) {
  const chat = useChat();
  const { toast } = useToast();
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<Conversation | null>(null);
  const [deleting, setDeleting] = useState(false);

  async function commitRename(id: string, title: string) {
    setRenamingId(null);
    const clean = title.trim().replace(/\s+/g, " ").slice(0, 120);
    const current = chat.conversations.find((c) => c.id === id);
    if (!clean || !current || clean === current.title) return;
    const ok = await chat.renameConversation(id, clean);
    toast(ok ? "Chat renamed" : "Couldn't rename the chat", ok ? "success" : "error");
  }

  async function togglePin(conversation: Conversation) {
    const pinning = !conversation.pinned;
    const ok = await chat.setPinned(conversation.id, pinning);
    toast(ok ? (pinning ? "Pinned to the top" : "Unpinned") : "Couldn't update the chat", ok ? "success" : "error");
  }

  async function exportChat(conversation: Conversation) {
    try {
      await exportConversation(conversation);
      toast("Exported as Markdown", "success");
    } catch {
      toast("Couldn't export this chat", "error");
    }
  }

  async function confirmDelete() {
    if (!pendingDelete) return;
    const target = pendingDelete;
    setDeleting(true);
    const ok = await chat.deleteConversation(target.id);
    setDeleting(false);
    setPendingDelete(null);
    if (ok) {
      toast("Chat deleted", "success");
      options?.onDeleted?.(target.id);
    } else {
      toast("Couldn't delete the chat", "error");
    }
  }

  const dialog = (
    <ConfirmDialog
      open={pendingDelete !== null}
      title="Delete this chat?"
      message={
        <>
          <strong>{pendingDelete?.title}</strong> and all of its messages will be permanently removed. This can't be undone.
        </>
      }
      confirmLabel="Delete chat"
      danger
      busy={deleting}
      onConfirm={() => void confirmDelete()}
      onCancel={() => { if (!deleting) setPendingDelete(null); }}
    />
  );

  return {
    renamingId,
    startRename: (id: string) => setRenamingId(id),
    cancelRename: () => setRenamingId(null),
    commitRename,
    togglePin,
    exportChat,
    askDelete: (conversation: Conversation) => setPendingDelete(conversation),
    dialog,
  };
}

export type ConversationActions = ReturnType<typeof useConversationActions>;
