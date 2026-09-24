import { Fragment } from "react";
import CitationBadge from "./CitationBadge";
import { Citation } from "../types";

/**
 * Renders `content` with every bracketed citation marker (`[1]`, `[2]`, ...)
 * replaced by a real, interactive CitationBadge in detailed views. The chat
 * window can opt out so the conversation stays focused on the answer itself.
 *
 * This is a pure text-position substitution, not a semantic one: the
 * writer's system prompt (see agents/writer.py's WRITER_SYSTEM) requires
 * these bracket markers to literally appear in the answer text and to
 * match the numbered `citations` list 1:1, so this never has to guess
 * which sentence a citation belongs to -- unlike claim-level verification
 * (see ClaimVerificationPanel.tsx), which can't be matched to exact text
 * spans and is shown separately instead of attempted inline here.
 */
export default function AnswerText({
  content,
  citations,
  showCitations = true,
}: {
  content: string;
  citations?: Citation[];
  showCitations?: boolean;
}) {
  if (!showCitations) {
    return <>{content.replace(/\s*\[\d+\](?=\s*[,.;:!?)]|$)/g, "").replace(/[ \t]{2,}/g, " ").trim()}</>;
  }

  if (!citations?.length) return <>{content}</>;

  const byIndex = new Map(citations.map((citation) => [citation.index, citation]));
  const parts = content.split(/(\[\d+\])/g);

  return (
    <>
      {parts.map((part, i) => {
        const match = /^\[(\d+)\]$/.exec(part);
        if (match) {
          const citation = byIndex.get(Number(match[1]));
          if (citation) {
            return (
              <CitationBadge key={i} citation={citation} inline />
            );
          }
        }
        return <Fragment key={i}>{part}</Fragment>;
      })}
    </>
  );
}
