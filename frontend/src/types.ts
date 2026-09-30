export interface AuthUser {
  id: string;
  name: string;
  username: string;
  email: string;
}

export interface Citation {
  index: number;
  source: string | null;
  modality: "text" | "image" | "pdf" | "structured" | null;
  page: number | null;
  score: number | null;
  /** Only present for a "structured" citation -- the exact read-only SQL
   * executed against the source table (see agents/structured_query.py). */
  sql?: string | null;
  /** Stable, versioned provenance id for this piece of evidence -- see
   * evidence/registry.py. The same document chunk (or SQL query, or model
   * explanation passage) always resolves to the same evidence_id, even
   * across re-ingestion. Null for citations recorded before this existed. */
  evidence_id?: string | null;
  /** Which ingestion attempt of the source document produced this
   * evidence (see api/routes_documents.py's doc.attempts). Absent for
   * structured/model-evidence citations, which have no ingestion version. */
  version?: number | null;
}

/** The calibrated confidence breakdown behind a turn's trust badge (see
 * evaluation/confidence.py) -- a second, complementary figure alongside
 * groundedness_score: how much the *process* that produced the answer
 * deserves trust, not just whether the critic approved this draft. */
export interface ConfidenceBreakdown {
  retrieval_quality: number;
  verifier_agreement: number;
  source_freshness: number;
  model_fit_quality: number;
  overall: number;
  notes: string[];
}

/** A contradiction agents/arbiter.py's find_contradictions flagged between
 * two claims that cite overlapping evidence but disagree on `supported`. */
export interface Contradiction {
  claim_a: string;
  claim_b: string;
  shared_citation_indices: number[];
}

/** Independent-provider verification + contradiction check (see
 * agents/arbiter.py). `ran` is false whenever there's no second,
 * genuinely independent provider configured to check against -- the
 * common case for a single-provider deployment. */
export interface Arbitration {
  ran: boolean;
  reason?: string;
  primary_role?: string;
  secondary_role?: string;
  primary_score?: number;
  secondary_score?: number;
  score_spread?: number;
  secondary_grounded?: boolean;
  contradictions: Contradiction[];
}

/** Which chat mode answered a turn. "knowledge_base" (default): the
 * original self-correcting RAG graph, answers only from retrieved/graded
 * evidence. "general": a direct, ungrounded API-style answer with no
 * knowledge-base retrieval at all. "hybrid": blends knowledge-base
 * evidence with the model's own general knowledge in one answer. */
export type ChatMode = "general" | "knowledge_base" | "hybrid";

export interface TraceStep {
  node: string;
  detail: string;
}

export interface ClaimCheck {
  claim: string;
  supported: boolean;
  citation_indices: number[];
  /** Durable evidence ids the claim's citation_indices resolved to (see
   * evidence/registry.py's attach_evidence_ids) -- empty when a citation
   * doesn't resolve to stable evidence (an older ingestion, or an
   * out-of-range index). */
  evidence_ids?: string[];
}

export interface ModelCall {
  role: string;
  provider: string;
  mode?: string;
}

/** The predictive-modeling route's structured verdict (see
 * agents/predict_agent.py's PredictAgent.run) -- undefined for every other
 * route, and for a *degraded* prediction (the model couldn't be fit, so
 * the turn falls back to a plain explanation with nothing here). */
export interface PredictedOutcome {
  target_column: string;
  value: string | number;
  /** Probability of `positive_class` (classification only, else null). */
  probability: number | null;
  positive_class: string | null;
  /** Probability of the value actually predicted -- may differ from
   * `probability` above when the predicted class isn't `positive_class`. */
  confidence: number | null;
  model_kind: "classification" | "regression";
  model_metric: { name: string; value: number };
  baseline_accuracy: number | null;
  training_rows: number;
  input_values: Record<string, unknown>;
  assumed_features: string[];
  unseen_categories: Record<string, unknown>;
  ignored_columns: string[];
  verified_explanation: boolean;
  answer_source: "template" | "llm";
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  correction_trace: TraceStep[];
  /** Per-claim verification detail persisted alongside the message (see
   * GET /api/chat/conversations/{id}/messages) -- empty for messages
   * recorded before this column existed. */
  claims?: ClaimCheck[];
  /** Per-turn trust signal persisted with the message (null for messages
   * recorded before it was stored). */
  groundedness_score?: number | null;
  verified?: boolean | null;
  /** Which chat mode produced this turn (see ChatMode) -- persisted
   * alongside the message (migration 0008); "knowledge_base" for rows
   * recorded before that column existed (see GET
   * /api/chat/conversations/{id}/messages). */
  mode?: ChatMode;
  /** Calibrated confidence persisted with the message (migration 0010) --
   * `confidence` is the quick-filter scalar (mirrors groundedness_score),
   * `confidence_breakdown` the full per-component detail (mirrors claims).
   * Both null for messages recorded before this existed. */
  confidence?: number | null;
  confidence_breakdown?: ConfidenceBreakdown | null;
  arbitration?: Arbitration | null;
  /** Persisted per turn (migration 0011) -- see PredictedOutcome. Null for
   * every non-predictive turn and for rows recorded before this existed. */
  predicted_outcome?: PredictedOutcome | null;
  created_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  /** Summary fields derived from the run's stored messages (see
   * GET /api/chat/conversations) -- what makes the runs list read as an
   * evidence log instead of a plain chat-history list. */
  message_count?: number;
  /** Assistant turns in the run, and the distinct source files cited across
   * them -- lets the Insights page total everything from ONE request. */
  assistant_messages?: number;
  sources?: string[];
  citation_count?: number;
  /** Pinned chats are listed first. */
  pinned?: boolean;
  /** Assistant answers that passed / failed verification, and the mean
   * groundedness score across scored answers (null when none was stored). */
  verified_count?: number;
  unverified_count?: number;
  avg_groundedness?: number | null;
  corrected?: boolean;
  /** Total self-correction trace steps across the run (0 means the
   * grader agent accepted the first draft every turn). */
  correction_steps?: number;
  /** True if any turn was answered by querying a tabular upload directly
   * (see agents/structured_query.py) instead of retrieved passages. */
  used_structured_query?: boolean;
  /** Count of cited evidence by modality, e.g. { pdf: 2, image: 1 }. */
  modalities?: Partial<Record<"text" | "image" | "pdf" | "structured", number>>;
}

/** A single rendered chat bubble, whether it just streamed in live or was
 * hydrated from a previously-saved conversation. */
export interface Turn {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  verified?: boolean;
  score?: number;
  claimCoverage?: number;
  corrections?: number;
  modelCalls?: ModelCall[];
  attachment?: string;
  /** Per-claim verification detail (claim text, whether it's supported,
   * and which numbered citations back it) -- see agents/grader.py's
   * grade_answer. Lets the UI show *which* sentence-level claims are
   * verified instead of only the aggregate claimCoverage percentage. */
  claims?: ClaimCheck[];
  /** Present only when hydrated from history — a completed run's recorded
   * self-correction steps, shown the same way the Runs page does. */
  correctionTrace?: TraceStep[];
  /** Which chat mode produced this turn (see ChatMode) -- undefined for
   * turns hydrated from before this field existed. */
  mode?: ChatMode;
  /** Calibrated confidence + independent-verifier arbitration for this
   * turn (see ConfidenceBreakdown/Arbitration) -- undefined for turns
   * hydrated from before these existed. */
  confidence?: ConfidenceBreakdown;
  arbitration?: Arbitration;
  /** Present only for a predictive-modeling turn -- see PredictedOutcome. */
  predictedOutcome?: PredictedOutcome;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  modality: "text" | "image" | "pdf" | "structured";
  num_chunks: number;
  size_bytes?: number;
  created_at: string;
  /** True for a CSV/tabular upload parsed into a real table instead of
   * being chunked as prose -- see rag/structured_store.py. */
  is_structured?: boolean;
  row_count?: number | null;
}

/** One exact-key or semantic cache's running totals -- see GET
 * /api/system/status's "cache" (answer paraphrases) and "grading_cache"
 * (per-passage relevance grading) fields. */
export interface CacheSummary {
  enabled: boolean;
  entries?: number;
  max_entries?: number;
  similarity_threshold?: number;
  hits?: number;
  misses?: number;
  hit_rate?: number;
  evictions?: number;
}

export interface SystemStatus {
  service: string;
  environment: string;
  models: { mode: string; local_fallback: boolean; providers: Record<string, { configured: boolean; model: string }> };
  vector_store: { backend: string; collection: string };
  self_correction: {
    retrieval_retries: number;
    generation_retries: number;
    groundedness_threshold: number;
    retrieval_strategy?: string;
    multi_query_count?: number;
    claim_verification?: boolean;
  };
  /** Semantic cache of whole verified answers, matched by paraphrase. */
  cache?: CacheSummary;
  /** Exact-match cache of per-passage relevance grading verdicts -- a
   * different, narrower cache than `cache` above (see
   * agents/grader.py's module docstring). */
  grading_cache?: CacheSummary;
}

export interface WsStepEvent {
  type: "step";
  node: string;
  detail: string;
}

export interface WsMetaEvent {
  type: "meta";
  conversation_id: string;
}

export interface WsTokenEvent {
  type: "token";
  text: string;
  /** "draft" is the writer's first pass; "repair" is a self-correction
   * rewrite triggered by the validator (see agents/writer.py's revise()).
   * A "repair" event always starts a fresh replacement of the streamed
   * text shown so far, never a continuation of the draft. */
  phase: "draft" | "repair";
}

export interface WsFinalEvent {
  type: "final";
  conversation_id: string;
  answer: string;
  citations: Citation[];
  verified: boolean;
  groundedness_score: number;
  relevant: boolean;
  critic_reason: string;
  claims: ClaimCheck[];
  claim_coverage: number;
  query_variants: string[];
  model_calls: ModelCall[];
  correction_count: number;
  trace: TraceStep[];
  route?: "structured_sql" | "predictive_model" | "text_rag" | "hybrid_rag" | "general";
  structured_sql?: string | null;
  /** Which chat mode this turn was answered under -- see ChatMode. Falls
   * back to "knowledge_base" on the frontend when absent (older server). */
  mode?: ChatMode;
  confidence?: ConfidenceBreakdown;
  arbitration?: Arbitration;
  /** Present only for a predictive-modeling turn -- see PredictedOutcome. */
  predicted_outcome?: PredictedOutcome;
}

export interface WsErrorEvent {
  type: "error";
  message: string;
  /** "conversation_gone": this conversation was deleted (from some other
   * tab/device/session) while this turn's pipeline work was still
   * running, so the answer couldn't be saved -- see
   * agents/orchestrator.py's ConversationGone. Absent for every other
   * error, which is a plain "something went wrong, try again". */
  code?: "conversation_gone";
}

export type WsEvent = WsStepEvent | WsFinalEvent | WsErrorEvent | WsMetaEvent | WsTokenEvent;
