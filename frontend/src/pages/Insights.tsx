import { useEffect, useState } from "react";
import { Conversation } from "../types";
import { apiGet } from "../api";

interface Stats {
  runs: number;
  exchanges: number;
  correctedRuns: number;
  citationsTotal: number;
  uniqueSources: number;
  lastRun: string | null;
}

export default function Insights() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        // ONE request. This used to fetch every conversation's messages one by one
        // (N+1 requests, all fired at once) just to add up numbers the list
        // endpoint now returns per conversation.
        const conversations = await apiGet<Conversation[]>("/api/chat/conversations");
        if (cancelled) return;

        const sources = new Set<string>();
        let exchanges = 0;
        let correctedRuns = 0;
        let citationsTotal = 0;
        conversations.forEach((c) => {
          exchanges += c.assistant_messages ?? 0;
          citationsTotal += c.citation_count ?? 0;
          if (c.corrected) correctedRuns += 1;
          c.sources?.forEach((source) => sources.add(source));
        });

        const lastRun = conversations.reduce<string | null>((latest, c) => {
          if (!latest || new Date(c.created_at) > new Date(latest)) return c.created_at;
          return latest;
        }, null);

        setStats({ runs: conversations.length, exchanges, correctedRuns, citationsTotal, uniqueSources: sources.size, lastRun });
        setError("");
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : "Unable to load insights.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => { cancelled = true; };
  }, []);

  const correctionRate = stats && stats.runs > 0 ? Math.round((stats.correctedRuns / stats.runs) * 100) : 0;
  const avgCitations = stats && stats.exchanges > 0 ? (stats.citationsTotal / stats.exchanges).toFixed(1) : "0";

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <div className="eyebrow">Observability</div>
          <h2>Insights</h2>
          <p className="lede">How much evidence is backing your answers, and how often Proofline had to self-correct before replying.</p>
        </div>
        <span className={error ? "badge warn" : "badge"}>
          {error ? "unreachable" : loading ? "loading" : `${stats?.runs ?? 0} ${stats?.runs === 1 ? "run" : "runs"}`}
        </span>
      </div>
      {error && <p className="badge warn">{error}</p>}
      {!error && (
        <div className="side-stack">
          <div className="panel side-panel score-card">
            <div className="eyebrow">Conversations</div>
            <h3>Total runs</h3>
            <div className="score">{stats?.runs ?? 0}</div>
            <p>Chats started against your knowledge base.</p>
            <div className="stat-row"><span>Answered exchanges</span><strong>{stats?.exchanges ?? 0}</strong></div>
            <div className="stat-row"><span>Last run</span><strong>{stats?.lastRun ? new Date(stats.lastRun).toLocaleString() : "—"}</strong></div>
          </div>
          <div className="panel side-panel score-card">
            <div className="eyebrow">Self-correction</div>
            <h3>Correction rate</h3>
            <div className="score">{correctionRate}%</div>
            <div className="progress-track"><span style={{ width: `${correctionRate}%` }} /></div>
            <p>Share of runs where Proofline caught and fixed a weak answer before replying.</p>
            <div className="stat-row"><span>Runs self-corrected</span><strong>{stats?.correctedRuns ?? 0}</strong></div>
          </div>
          <div className="panel side-panel score-card">
            <div className="eyebrow">Evidence</div>
            <h3>Citations</h3>
            <div className="score">{stats?.citationsTotal ?? 0}</div>
            <p>Source citations backing every answer, drawn from your uploaded documents.</p>
            <div className="stat-row"><span>Unique sources cited</span><strong>{stats?.uniqueSources ?? 0}</strong></div>
            <div className="stat-row"><span>Avg. citations / answer</span><strong>{avgCitations}</strong></div>
          </div>
        </div>
      )}
      {!error && !loading && stats?.runs === 0 && <p className="muted" style={{ marginTop: 18 }}>Start a chat to see insights here.</p>}
    </div>
  );
}
