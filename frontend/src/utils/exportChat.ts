import { apiGet } from "../api";
import { Conversation, Message } from "../types";
import { fullDate } from "./format";

/** A filesystem-safe name, e.g. "What is avg data..." -> "what-is-avg-data". */
export function slugify(text: string, fallback = "chat"): string {
  const slug = text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return slug || fallback;
}

/** Readable Markdown transcript, including the evidence behind every answer. */
export function conversationToMarkdown(conversation: Pick<Conversation, "title" | "created_at">, messages: Message[]): string {
  const lines: string[] = [`# ${conversation.title || "Conversation"}`, "", `_Exported from Proofline · started ${fullDate(conversation.created_at)}_`, ""];
  for (const message of messages) {
    if (message.role === "user") {
      lines.push(`## You`, "", message.content, "");
      continue;
    }
    const trust =
      message.groundedness_score !== null && message.groundedness_score !== undefined
        ? ` — ${message.verified ? "verified" : "unverified"}, groundedness ${Math.round(message.groundedness_score * 100)}%`
        : "";
    lines.push(`## Proofline${trust}`, "", message.content, "");
    if (message.citations?.length) {
      lines.push("**Sources**", "");
      for (const citation of message.citations) {
        const where = [citation.modality, citation.page ? `page ${citation.page}` : null].filter(Boolean).join(", ");
        lines.push(`- [${citation.index}] ${citation.source ?? "unknown source"}${where ? ` (${where})` : ""}`);
        if (citation.sql) lines.push("", "  ```sql", `  ${citation.sql}`, "  ```", "");
      }
      lines.push("");
    }
  }
  return lines.join("\n");
}

export function downloadText(filename: string, text: string, mime = "text/markdown"): void {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Give the browser a moment to start the download before releasing the blob.
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/** Fetches the messages and downloads them as a .md file. */
export async function exportConversation(conversation: Pick<Conversation, "id" | "title" | "created_at">): Promise<void> {
  const messages = await apiGet<Message[]>(`/api/chat/conversations/${conversation.id}/messages`);
  downloadText(`${slugify(conversation.title)}.md`, conversationToMarkdown(conversation, messages));
}

/** Copies text to the clipboard, falling back for non-secure (plain http LAN) origins. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to the legacy path
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  } catch {
    return false;
  }
}
