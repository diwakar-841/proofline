import { Conversation } from "../../types";

export type RunStatusKind = "verified" | "unverified" | "unscored";

/** Overall trust status of a run, from the per-answer verification counts. */
export function runStatus(conversation: Conversation): { kind: RunStatusKind; label: string } {
  if ((conversation.unverified_count ?? 0) > 0) return { kind: "unverified", label: "Unverified" };
  if ((conversation.verified_count ?? 0) > 0) return { kind: "verified", label: "Verified" };
  return { kind: "unscored", label: "Not scored" };
}

export type RunFilter = "all" | "verified" | "unverified" | "corrected" | "sql";

export function matchesFilter(conversation: Conversation, filter: RunFilter): boolean {
  switch (filter) {
    case "verified":
      return runStatus(conversation).kind === "verified";
    case "unverified":
      return runStatus(conversation).kind === "unverified";
    case "corrected":
      return !!conversation.corrected;
    case "sql":
      return !!conversation.used_structured_query;
    default:
      return true;
  }
}
