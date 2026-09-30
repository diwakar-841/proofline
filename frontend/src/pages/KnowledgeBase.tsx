import { useCallback, useEffect, useMemo, useState } from "react";
import ConfirmDialog from "../components/ConfirmDialog";
import { DocumentSummary } from "../types";
import { API_URL, apiGet, authHeaders, notifyIfSessionExpired, notifyIfSessionExpiredStatus, readableDetail, uploadFile } from "../api";

// Kept in sync with the backend's settings.max_upload_bytes (see
// backend/app/config.py) and the "up to 20 MB" copy in the dropzone below.
// Rejecting an oversized file here, before it goes anywhere, saves the
// user from watching a large upload crawl across a slow connection only to
// be turned away by the server at the very end.
const MAX_UPLOAD_BYTES = 20_000_000;

function formatBytes(bytes?: number): string {
  if (!bytes) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

/** Structured (tabular) uploads are parsed into a real table instead of
 * being chunked as prose (see backend rag/structured_store.py), so their
 * "num_chunks" is just the single descriptive blurb kept around for search
 * -- showing it here would read as "this 500-row CSV only has 1 chunk",
 * which looks broken rather than intentional. Row count is the number
 * that actually describes the data. */
function coverageLabel(doc: DocumentSummary): string {
  if (doc.is_structured) {
    return doc.row_count != null ? `${doc.row_count.toLocaleString()} rows` : "structured";
  }
  return `${doc.num_chunks} ${doc.num_chunks === 1 ? "chunk" : "chunks"}`;
}

/** Buckets a source by how recently it was added -- docs already arrive
 * newest-first (see backend routes_documents.list_documents), so grouping
 * just needs to bucket in that same order, the way a phone's search groups
 * recent results by "Today" / "This week" / ... */
function recencyBucket(iso: string): string {
  const date = new Date(iso);
  const now = new Date();
  if (date.toDateString() === now.toDateString()) return "Today";
  const diffDays = (now.getTime() - date.getTime()) / 86_400_000;
  if (diffDays < 7) return "This week";
  if (date.getFullYear() === now.getFullYear() && date.getMonth() === now.getMonth()) return "This month";
  return "Earlier";
}

type ModalityFilter = "all" | DocumentSummary["modality"];

const MODALITY_LABEL: Record<DocumentSummary["modality"], string> = {
  pdf: "PDF",
  image: "Image",
  structured: "CSV / table",
  text: "Text",
};

function ModalityIcon({ modality }: { modality: DocumentSummary["modality"] }) {
  switch (modality) {
    case "pdf":
      return (
        <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <path d="M5.5 3.3H11.8L14.5 6V16.7H5.5V3.3Z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
          <path d="M11.8 3.3V6H14.5" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
        </svg>
      );
    case "image":
      return (
        <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <rect x="3.3" y="4.4" width="13.4" height="11.2" rx="1.6" stroke="currentColor" strokeWidth="1.4" />
          <circle cx="7.3" cy="8.2" r="1.3" stroke="currentColor" strokeWidth="1.4" />
          <path d="M3.8 14.2L7.6 10.4L10 12.8L13 9.8L16.2 13" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
        </svg>
      );
    case "structured":
      return (
        <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <rect x="3.3" y="4" width="13.4" height="12" rx="1.4" stroke="currentColor" strokeWidth="1.4" />
          <path d="M3.3 8.6H16.7M8.4 4V16" stroke="currentColor" strokeWidth="1.4" />
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <path d="M5 3.3H15V16.7H5V3.3Z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
          <path d="M7.4 7.4H12.6M7.4 10H12.6M7.4 12.6H10.6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
        </svg>
      );
  }
}

export default function KnowledgeBase() {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [busy, setBusy] = useState(false);
  // 0-100 while a real upload-progress event is arriving; null before a
  // request starts or once it's finished. Kept separate from `busy` so the
  // status line can show a percentage instead of a bare "Indexing…" that
  // gives no sign of life on a slow connection (see api.ts's uploadFile).
  const [progress, setProgress] = useState<number | null>(null);
  const [message, setMessage] = useState("");
  // Tracked explicitly: the badge style used to be guessed from the words "fail" /
  // "could not" in the text, so server errors such as "unsupported file type" or
  // "file exceeds 20000000 bytes" were styled like success messages.
  const [messageIsError, setMessageIsError] = useState(false);
  const [loadError, setLoadError] = useState("");
  // Pending image waiting on an optional caption before it's indexed. The
  // backend embeds/grades/reranks images using this text (falling back to
  // the filename when it's left blank) since there's no real image
  // understanding without it, so surfacing the field here is what makes
  // uploaded photos actually retrievable by their content instead of only
  // by chance.
  const [pendingImage, setPendingImage] = useState<File | null>(null);
  const [caption, setCaption] = useState("");
  const [query, setQuery] = useState("");
  const [modalityFilter, setModalityFilter] = useState<ModalityFilter>("all");
  // Nothing is listed until the search box has actually been opened --
  // tapping it (or picking a type) reveals sources grouped by recency;
  // typing narrows that same list. Closing it (the X) hides everything
  // again instead of leaving a full table sitting on the page by default.
  const [searchActive, setSearchActive] = useState(false);
  // A native window.confirm() used to gate delete here -- the only place in
  // the app not using the styled ConfirmDialog every other delete (chats,
  // in useConversationActions.tsx) already goes through, so removing a
  // source looked like a different, unstyled app for one modal.
  const [pendingRemove, setPendingRemove] = useState<DocumentSummary | null>(null);
  const [removing, setRemoving] = useState(false);

  const refresh = useCallback(() => {
    apiGet<DocumentSummary[]>("/api/documents")
      .then((data) => { setDocs(data); setLoadError(""); })
      .catch((err) => setLoadError(err instanceof Error ? err.message : "Unable to load documents."));
  }, []);
  useEffect(refresh, [refresh]);

  async function upload(file?: File, imageCaption?: string) {
    if (!file) return;
    if (file.size > MAX_UPLOAD_BYTES) {
      setMessageIsError(true);
      setMessage(`${file.name} is ${formatBytes(file.size)} — the limit is ${formatBytes(MAX_UPLOAD_BYTES)}.`);
      setPendingImage(null);
      setCaption("");
      return;
    }
    setBusy(true);
    setProgress(0);
    setMessage("");
    setMessageIsError(false);
    try {
      const data = new FormData();
      data.append("file", file);
      if (imageCaption) data.append("caption", imageCaption);
      const { status, body } = await uploadFile("/api/documents/upload", data, (fraction) =>
        setProgress(Math.round(fraction * 100))
      );
      if (status < 200 || status >= 300) {
        notifyIfSessionExpiredStatus(status);
        throw new Error(readableDetail(body, status));
      }
      const result = body as { deduplicated?: boolean; row_count?: number };
      setMessageIsError(false);
      setMessage(
        result.deduplicated
          ? `${file.name} was already indexed — reused the existing entry.`
          : result.row_count != null
          ? `${file.name} indexed as a structured table (${result.row_count.toLocaleString()} rows).`
          : `${file.name} indexed successfully.`
      );
      refresh();
    } catch (err) {
      setMessageIsError(true);
      setMessage(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setBusy(false);
      setProgress(null);
      setPendingImage(null);
      setCaption("");
    }
  }

  function handleFilePicked(file?: File) {
    if (!file) return;
    // Checked here too (upload() checks it again before actually sending
    // the file): an oversized image used to only get this message *after*
    // the user typed a caption and clicked "Index image", since the
    // caption panel below opened first and upload() wasn't called until
    // that click. Checking up front means an oversized file is rejected
    // immediately, the same as it already was for every non-image file.
    if (file.size > MAX_UPLOAD_BYTES) {
      setMessageIsError(true);
      setMessage(`${file.name} is ${formatBytes(file.size)} — the limit is ${formatBytes(MAX_UPLOAD_BYTES)}.`);
      return;
    }
    if (file.type.startsWith("image/")) {
      // Let the user attach a caption before indexing instead of uploading
      // immediately -- without one, retrieval can only go by the filename.
      setPendingImage(file);
      setCaption("");
      return;
    }
    void upload(file);
  }

  async function confirmRemove() {
    if (!pendingRemove) return;
    const doc = pendingRemove;
    setRemoving(true);
    try {
      const response = await fetch(`${API_URL}/api/documents/${doc.id}`, { method: "DELETE", headers: authHeaders() });
      if (!response.ok) {
        notifyIfSessionExpired(response);
        throw new Error(`Could not remove ${doc.filename}.`);
      }
      setMessage("");
      setMessageIsError(false);
      refresh();
    } catch (err) {
      setMessageIsError(true);
      setMessage(err instanceof Error ? err.message : "Could not remove the document.");
    } finally {
      setRemoving(false);
      setPendingRemove(null);
    }
  }

  function closeSearch() {
    setSearchActive(false);
    setQuery("");
    setModalityFilter("all");
  }

  const countsByModality = useMemo(() => {
    const counts: Partial<Record<DocumentSummary["modality"], number>> = {};
    for (const doc of docs) counts[doc.modality] = (counts[doc.modality] ?? 0) + 1;
    return counts;
  }, [docs]);

  const filteredDocs = useMemo(() => {
    const term = query.trim().toLowerCase();
    return docs.filter((doc) => {
      if (modalityFilter !== "all" && doc.modality !== modalityFilter) return false;
      if (term && !doc.filename.toLowerCase().includes(term)) return false;
      return true;
    });
  }, [docs, query, modalityFilter]);

  // Grouped for display only when the search is actually open -- docs
  // already arrive newest-first, so each bucket's contents stay in that
  // order.
  const groupedDocs = useMemo(() => {
    const groups: { label: string; items: DocumentSummary[] }[] = [];
    const order = ["Today", "This week", "This month", "Earlier"];
    const byLabel = new Map<string, DocumentSummary[]>();
    for (const doc of filteredDocs) {
      const label = recencyBucket(doc.created_at);
      if (!byLabel.has(label)) byLabel.set(label, []);
      byLabel.get(label)!.push(doc);
    }
    for (const label of order) {
      const items = byLabel.get(label);
      if (items?.length) groups.push({ label, items });
    }
    return groups;
  }, [filteredDocs]);

  const modalityTabs: { key: ModalityFilter; label: string }[] = [
    { key: "all", label: "All" },
    { key: "pdf", label: MODALITY_LABEL.pdf },
    { key: "image", label: MODALITY_LABEL.image },
    { key: "structured", label: MODALITY_LABEL.structured },
    { key: "text", label: MODALITY_LABEL.text },
  ];

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <div className="eyebrow">Corpus / ingestion</div>
          <h2>Knowledge base</h2>
          <p className="lede">Upload documents to build the evidence index.</p>
        </div>
        <div className="badge"><span className="status-dot" /> {docs.length} {docs.length === 1 ? "source" : "sources"}</div>
      </div>
      <div className="panel knowledge-panel">
        <label className="dropzone">
          <span className="dropzone-icon" aria-hidden="true">＋</span>
          <strong>Drop a source here or choose a file</strong>
          <span>PDF, text, markdown, image, or CSV (parsed as a queryable table), up to 20 MB</span>
          <input
            type="file"
            accept=".pdf,.txt,.md,.csv,image/*"
            disabled={busy}
            onChange={(event) => handleFilePicked(event.target.files?.[0])}
            aria-label="Upload a document to the knowledge base"
          />
        </label>
        {pendingImage && (
          <div className="upload-caption-panel">
            <span>Add an optional caption for <strong>{pendingImage.name}</strong> — this is what grading, reranking, and search actually read, since the pipeline can't see the pixels.</span>
            <input
              type="text"
              value={caption}
              onChange={(event) => setCaption(event.target.value)}
              placeholder="e.g. Headshot of a man in a blue shirt smiling"
              aria-label="Optional image caption"
              disabled={busy}
            />
            <div className="caption-actions">
              <button className="primary" disabled={busy} onClick={() => void upload(pendingImage, caption)}>
                {busy ? "Indexing…" : "Index image"}
              </button>
              <button className="ghost" disabled={busy} onClick={() => { setPendingImage(null); setCaption(""); }}>
                Cancel
              </button>
            </div>
          </div>
        )}
        {busy && (
          <div className="upload-progress">
            <div className="upload-progress-track">
              <span style={{ width: `${progress ?? 0}%` }} />
            </div>
            <p className="upload-status">{progress != null ? `Indexing… ${progress}%` : "Indexing…"}</p>
          </div>
        )}
        {message && <p className={messageIsError ? "status-message warn" : "status-message"}>{message}</p>}
        {loadError && <p className="status-message warn">{loadError}</p>}

        <div className="kb-search" data-active={searchActive || undefined}>
          <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <circle cx="9" cy="9" r="5.6" stroke="currentColor" strokeWidth="1.5" />
            <path d="M17 17L13.4 13.4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
          <input
            value={query}
            onChange={(event) => { setQuery(event.target.value); setSearchActive(true); }}
            onFocus={() => setSearchActive(true)}
            placeholder="Search sources by filename…"
            aria-label="Search knowledge base by filename"
          />
          {searchActive && (
            <button type="button" className="kb-search-close" onClick={closeSearch} aria-label="Close search">
              <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <path d="M5 5L15 15M15 5L5 15" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
            </button>
          )}
        </div>

        {searchActive && (
          <>
            <div className="kb-filters" role="tablist" aria-label="Filter sources by type">
              {modalityTabs.map((tab) => (
                <button
                  key={tab.key}
                  type="button"
                  role="tab"
                  aria-selected={modalityFilter === tab.key}
                  className={modalityFilter === tab.key ? "chip active" : "chip"}
                  onClick={() => setModalityFilter(tab.key)}
                >
                  {tab.label}
                  <span className="chip-count">{tab.key === "all" ? docs.length : countsByModality[tab.key as DocumentSummary["modality"]] ?? 0}</span>
                </button>
              ))}
            </div>

            <div className="kb-results">
              {docs.length === 0 ? (
                <p className="empty-table">{loadError ? "Documents are unavailable right now." : "No sources yet — upload one above."}</p>
              ) : groupedDocs.length === 0 ? (
                <p className="empty-table">No sources match your search or filter.</p>
              ) : groupedDocs.map((group) => (
                <div className="kb-result-group" key={group.label}>
                  <div className="rail-label kb-result-group-label">{group.label}</div>
                  {group.items.map((doc) => (
                    <div className="kb-result-row" key={doc.id}>
                      <span className="kb-result-icon"><ModalityIcon modality={doc.modality} /></span>
                      <div className="kb-result-info">
                        <strong>{doc.filename}</strong>
                        <span className="muted">
                          {MODALITY_LABEL[doc.modality]} · {coverageLabel(doc)} · {formatBytes(doc.size_bytes)}
                        </span>
                      </div>
                      <button className="ghost danger" onClick={() => setPendingRemove(doc)}>Remove</button>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </>
        )}
      </div>
      <ConfirmDialog
        open={pendingRemove !== null}
        title="Remove this source?"
        message={
          <>
            <strong>{pendingRemove?.filename}</strong> will be removed from the knowledge base and won't be cited in future answers. This can't be undone.
          </>
        }
        confirmLabel="Remove"
        danger
        busy={removing}
        onConfirm={() => void confirmRemove()}
        onCancel={() => { if (!removing) setPendingRemove(null); }}
      />
    </div>
  );
}
