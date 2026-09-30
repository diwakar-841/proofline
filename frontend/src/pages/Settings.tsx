import { useEffect, useState } from "react";
import { SystemStatus } from "../types";
import { apiGet } from "../api";

export default function Settings() {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    apiGet<SystemStatus>("/api/system/status")
      .then((data) => { setStatus(data); setError(""); })
      .catch((err) => setError(err instanceof Error ? err.message : "Unable to reach the service."));
  }, []);

  const providers = Object.entries(status?.models.providers ?? {});

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <div className="eyebrow">Runtime / observability</div>
          <h2>System</h2>
          <p className="lede">Active model routing and self-correction configuration.</p>
        </div>
        <span className={error ? "badge warn" : "badge"}>{error ? "unreachable" : status?.environment ?? "loading"}</span>
      </div>
      {error && <p className="badge warn">{error}</p>}
      <div className="settings-grid">
        <div className="panel info-card">
          <h3>Model mesh</h3>
          {providers.length === 0 && !error && <p className="muted">Loading provider configuration…</p>}
          {providers.map(([name, provider]) => (
            <div className="provider" key={name}>
              <span>{name}</span>
              <span className={provider.configured ? "badge" : "badge warn"}>{provider.configured ? provider.model : "not configured"}</span>
            </div>
          ))}
          <div className="provider"><span>Selection</span><strong>{status?.models.mode ?? "—"}</strong></div>
        </div>
        <div className="panel info-card">
          <h3>Self-correction policy</h3>
          <div className="provider"><span>Retrieval retries</span><strong>{status?.self_correction.retrieval_retries ?? "—"}</strong></div>
          <div className="provider"><span>Generation retries</span><strong>{status?.self_correction.generation_retries ?? "—"}</strong></div>
          <div className="provider"><span>Groundedness threshold</span><strong>{status ? `${Math.round(status.self_correction.groundedness_threshold * 100)}%` : "—"}</strong></div>
          <div className="provider"><span>Vector backend</span><strong>{status?.vector_store.backend ?? "—"}</strong></div>
        </div>
        <div className="panel info-card">
          <h3>Caching</h3>
          <div className="provider">
            <span>Answer cache</span>
            <strong>{status?.cache?.enabled ? `${Math.round((status.cache.hit_rate ?? 0) * 100)}% hit rate · ${status.cache.entries ?? 0} cached` : status ? "disabled" : "—"}</strong>
          </div>
          <div className="provider">
            <span>Grading cache</span>
            <strong>{status?.grading_cache?.enabled ? `${Math.round((status.grading_cache.hit_rate ?? 0) * 100)}% hit rate · ${status.grading_cache.entries ?? 0} cached` : status ? "disabled" : "—"}</strong>
          </div>
        </div>
      </div>
    </div>
  );
}
