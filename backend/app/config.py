"""Typed, environment-driven production configuration."""
from functools import lru_cache
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Proofline RAG"
    environment: Literal["development", "staging", "production"] = "development"
    # Applied by app/main.py (logging.basicConfig). Without this the root logger
    # stays at WARNING, so INFO lines such as the dev-mode verification e-mail
    # (app/core/email.py) were silently dropped.
    log_level: str = "INFO"
    allowed_origins: str = "http://localhost:5173"
    # Off by default: trusting X-Forwarded-For/X-Real-IP from an arbitrary
    # caller lets that caller pick its own rate-limit identity for free.
    # Set true only when the app sits behind a reverse proxy/load balancer
    # you control that sets these headers itself -- see
    # app/api/rate_limit.py's client_identifier for how this is used.
    trust_proxy_headers: bool = False
    # Optional protection for deployments exposed beyond localhost. Keep empty
    # for a single-user Termux install; never put a token in source control.
    api_auth_token: str = ""

    # Provider-neutral model routing. Each role can use a different provider/model.
    llm_provider: Literal["auto", "openai", "anthropic", "gemini", "local"] = "auto"
    planner_provider: str = ""
    generator_provider: str = ""
    critic_provider: str = ""
    validator_provider: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"
    claude_model: str = "claude-sonnet-4-6"
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    # Keep the default on the model currently available to the configured
    # Gemini API key. The old gemini-2.5-flash model can return 404 for newer
    # accounts even though it still appears in some documentation.
    gemini_model: str = "gemini-3.5-flash-lite"
    # Used once when a stale model configured in an existing .env returns 404.
    # This lets an upgraded deployment recover without requiring a manual
    # config edit, while still honoring an explicitly configured model first.
    gemini_fallback_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = 45
    llm_max_attempts: int = 3
    llm_circuit_breaker_failures: int = 4
    llm_circuit_breaker_seconds: int = 60

    # Replit AI integrations may populate these without requiring user keys.
    ai_integrations_openai_base_url: str = ""
    ai_integrations_openai_api_key: str = ""
    ai_integrations_anthropic_base_url: str = ""
    ai_integrations_anthropic_api_key: str = ""
    ai_integrations_gemini_base_url: str = ""
    ai_integrations_gemini_api_key: str = ""

    # --- Qdrant ---
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "multimodal_rag"
    # A batched upsert (see vector_store.add_chunks, _UPSERT_BATCH=128) waits
    # for Qdrant to actually index the points (wait=True) before returning.
    # 5s left no headroom for a hosted/free-tier Qdrant instance under any
    # real latency or a large batch, so a slow-but-healthy write raised a
    # plain timeout and the whole upload came back as "could not be
    # indexed, please try again" even though nothing was actually wrong.
    qdrant_timeout_seconds: float = 20
    qdrant_prefer_grpc: bool = False
    vector_store_mode: Literal["qdrant", "memory"] = "qdrant"
    local_index_path: str = "./data/vector-index.json"

    # --- Embeddings / reranking ---
    # These are ONNX exports of the same CLIP ViT-B/32 checkpoint (served via
    # fastembed/onnxruntime, no torch), so text and image vectors still land
    # in the same 512-dim joint space -- that's what makes retrieval
    # genuinely multi-modal rather than two separate indexes. Swapped from
    # sentence-transformers' torch-backed clip-ViT-B-32 because loading torch
    # + the raw CLIP weights peaks at well over 1GB RSS, which a Railway
    # instance under ~1GB OOM-kills mid-startup (see the prewarm thread in
    # main.py) -- the container never got a chance to report an error, it
    # was just `Killed` by the kernel and restarted into the same crash loop.
    # The ONNX/onnxruntime versions do the same job in well under 300MB.
    clip_text_model_name: str = "Qdrant/clip-ViT-B-32-text"
    clip_image_model_name: str = "Qdrant/clip-ViT-B-32-vision"
    reranker_model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    embedding_dim: int = 512
    # Caps onnxruntime's internal thread pool per model. Left unbounded, it
    # sizes itself off the host's core count, which on a shared/burstable
    # vCPU host (again, Railway-shaped) inflates both memory and contention
    # under concurrent requests -- exactly the "crashes under load" symptom,
    # separate from (but adjacent to) the startup OOM this file's other
    # comment describes.
    onnx_threads: int = 2

    # --- Self-correction loop tuning ---
    max_retrieval_retries: int = 2
    max_generation_retries: int = 2
    relevance_score_threshold: float = 0.55
    top_k_retrieval: int = 8
    top_k_after_rerank: int = 4
    retrieval_strategy: Literal["hybrid", "dense", "lexical"] = "hybrid"
    multi_query_count: int = 3
    rrf_k: int = 60
    max_context_chars: int = 18_000
    min_groundedness_score: float = 0.72
    max_query_chars: int = 2000
    max_upload_bytes: int = 20_000_000
    max_upload_filename_chars: int = 240
    max_documents: int = 10_000
    rate_limit_per_minute: int = 30
    max_trace_items: int = 40
    # Upper bound on PDF pages that will be text-extracted + embedded for one
    # upload (a 20 MB PDF can hold thousands of pages).
    max_pdf_pages: int = 500

    # --- Ingestion durability / reconciliation ---
    # A Document row is written with status="processing" before any
    # chunking/embedding/table-creation happens (see
    # app/api/routes_documents.py), so a crash mid-upload leaves a
    # detectable row instead of only orphaned Qdrant vectors / SQLite
    # tables. scripts/reconcile_ingestion.py treats a row still
    # "processing" past this many seconds as abandoned by a crashed
    # worker and cleans it up. Comfortably above max_pdf_pages/
    # max_upload_bytes' realistic worst-case processing time.
    ingestion_reconcile_stuck_after_seconds: int = 1800

    # --- Structured (tabular) data ---
    # CSV uploads are parsed into real SQLite tables (see
    # rag/structured_store.py) instead of being chunked as prose, so
    # aggregate/filter questions ("average of column X", "rows where Y")
    # are answered by executing SQL over every row instead of grounding a
    # computed value in a handful of semantically retrieved chunks --
    # something the groundedness critic (agents/grader.py) can never
    # certify for a derived value, no matter how good the model is.
    # SQLite (stdlib, no compiled dependency to install) rather than
    # DuckDB specifically because this app runs on Termux, where there's
    # no prebuilt Android wheel for DuckDB and building it from source
    # fails on the NDK's bundled libarchive.
    structured_db_path: str = "./data/structured.sqlite3"
    # Bounded the same way retrieval/generation retries are bounded above:
    # one shot plus one repair attempt using the previous error as feedback.
    sql_max_attempts: int = 2
    # Caps how many result rows are pulled back into the answer-summarizing
    # prompt -- large aggregate results (COUNT, AVG, ...) are one row
    # anyway; this guards the rare "list every matching row" query.
    sql_row_limit: int = 200
    # Wall-clock cap on one generated query (see rag/structured_store.py).
    sql_timeout_seconds: float = 5.0

    # --- Predictive modeling ---
    # A different question shape than the SQL path above: "what's the
    # average price" computes over EXISTING rows; "will a customer with
    # these attributes churn" has no existing row to query at all -- it
    # needs a model fit to history (see rag/model_store.py) plus a
    # grounded account of why the model landed where it did (see
    # agents/predict_agent.py). Bounds below mirror the SQL path's
    # row_limit/max_attempts reasoning: cheap floor against fitting a
    # model to noise, generous ceiling against an unbounded training scan.
    predict_min_training_rows: int = 20
    predict_max_training_rows: int = 5000

    # --- Semantic answer cache ---
    # Caches *verified* pipeline outputs (see graph/pipeline.py) keyed by
    # cosine similarity between query embeddings, so paraphrased repeats of
    # a question already answered (and passed grounding/relevance grading)
    # can be served without re-running retrieval, grading, and generation.
    # Scoped per knowledge-base state (see graph/pipeline.py's
    # kb_fingerprint) so it can never serve a cached answer that cites a
    # since-deleted document.
    cache_enabled: bool = True
    cache_max_entries: int = 256
    cache_ttl_seconds: float = 900
    cache_similarity_threshold: float = 0.96

    # --- Document-relevance grading cache ---
    # Exact-match cache (app/cache/ttl_lru_cache.py's TTLLRUCache) keyed by
    # (query, passage text): "have we already graded this exact passage
    # against this exact question this process's lifetime?" A hit skips
    # GraderAgent.grade_documents' per-passage LLM call entirely. This is a
    # different, narrower cache than the semantic answer cache above (which
    # matches *paraphrases* of a whole verified answer): the same physical
    # chunk is graded again, byte-for-byte, whenever the retrieval-
    # correction loop's transform_query rewrites a weak query and
    # retrieves overlapping candidates, whenever a multi-query variant
    # surfaces a chunk another variant already fetched under a different
    # id, and whenever two different users ask the same or a very similarly
    # -phrased question -- all common, not edge cases, in a shared
    # knowledge base. TTLLRUCache existed in this codebase already but was
    # never wired into anything; this is that wiring.
    grading_cache_enabled: bool = True
    grading_cache_max_entries: int = 2048
    grading_cache_ttl_seconds: float = 900

    # --- Conversation memory ---
    # Reuse the already-persisted conversation rows instead of adding a
    # second memory service. Only the recent bounded tail is placed in model
    # prompts, so follow-ups work without unbounded token/cost growth.
    memory_enabled: bool = True
    memory_max_messages: int = 8
    memory_max_chars: int = 6_000
    memory_max_message_chars: int = 1_200

    # --- Concurrency ---
    # Both of these fan out independent, blocking network calls (one Qdrant
    # search per query variant; one grading LLM call per retrieved passage)
    # across a small thread pool. Network I/O releases the GIL, so this
    # turns what used to be N sequential round trips into roughly one
    # round trip's worth of wall-clock time. See agents/retriever.py and
    # agents/grader.py.
    retrieval_max_workers: int = 4
    grading_max_workers: int = 4

    # --- Rate limiting ---
    # "memory" (default) keeps the existing process-local limiter, correct
    # for a single-process/Termux install. "redis" backs it with a Redis
    # Lua script for atomic, correct enforcement across multiple
    # processes/replicas sharing one Redis instance -- see api/rate_limit.py.
    # An unreachable/misconfigured Redis falls back to "memory" automatically
    # rather than taking the API down.
    rate_limit_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://127.0.0.1:6379/0"

    # --- Observability ---
    # Exposes /metrics in Prometheus text format when prometheus_client is
    # installed (see requirements-observability.txt). Safe to leave enabled
    # even when the package isn't installed -- app/observability/metrics.py
    # degrades to no-op recording and an empty /metrics body.
    metrics_enabled: bool = True
    # Defense-in-depth header check for JSON endpoints (uploads have their own,
    # stream-enforced limit in routes_documents.py). Generously sized relative
    # to max_query_chars so legitimate requests never trip it.
    max_chat_body_bytes: int = 65_536

    # --- Relational DB ---
    # PostgreSQL only. Must be set via .env (or the environment) — no local
    # file-based fallback.
    database_url: str = "postgresql+pg8000://postgres:postgres@127.0.0.1:5432/proofline"
    # Used by app/db/wait_for_db.py (run before Alembic, see Dockerfile CMD)
    # to poll a slow-to-start Postgres instead of crash-looping on it.
    db_wait_timeout_seconds: float = 30
    db_wait_interval_seconds: float = 1

    # --- User accounts (register / login / password reset) ---
    # Signs session tokens and the short-lived "set password" token issued
    # after email verification (see app/core/security.py). A stateless
    # HMAC-signed token is used instead of a DB-backed session table or a
    # JWT library -- both avoid compiled dependencies, matching this
    # project's Termux constraints (see app/db/session.py's docstring).
    # Leave unset only for local/dev: a random secret is generated once per
    # process start, which means every session is invalidated on restart.
    auth_jwt_secret: str = ""
    auth_session_ttl_seconds: int = 60 * 60 * 24 * 7  # 7 days
    auth_set_password_ttl_seconds: int = 60 * 15  # 15 minutes
    auth_otp_length: int = 6
    auth_otp_ttl_seconds: int = 60 * 10  # 10 minutes
    auth_otp_max_attempts: int = 5
    auth_reset_password_ttl_seconds: int = 60 * 30  # 30 minutes
    auth_password_min_length: int = 8
    auth_rate_limit_per_minute: int = 5
    # When true, every chat/document route requires a valid user session token
    # and the shared anonymous workspace (user_id IS NULL) is disabled. Leave
    # false only for a single-user/Termux install with no accounts. Recommended
    # true for any multi-user deployment.
    require_user_auth: bool = False
    # Used to build the verification/reset links emailed to the user, e.g.
    # "{frontend_base_url}/verify-email?token=...". Must be the real
    # deployed frontend origin in production.
    frontend_base_url: str = "http://localhost:5173"

    # --- Outbound email (verification / password reset) ---
    # Two delivery paths, checked in this order by app/core/email.py:
    #   1. Resend (HTTP API, api.resend.com) -- works on hosts that block
    #      outbound SMTP entirely (e.g. Railway's Free/Hobby tiers).
    #   2. stdlib smtplib -- no extra dependency, good for Termux/local mail.
    # If neither is configured, emails are written to the application log
    # instead of actually being sent, so registration and password reset
    # can still be exercised end-to-end without either provider.
    resend_api_key: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = "no-reply@proofline.local"
    smtp_use_tls: bool = True

    # --- Evaluation regression gate (app/evaluation/eval_runner.py) ---
    # Separate from min_groundedness_score above: that value gates what the
    # *live pipeline* accepts as a good-enough single answer at request
    # time; these gate the *aggregate* offline eval run used as a
    # regression check after a prompt/chunking/model change (see the
    # "evaluation depth" gap this closes). A deliberately lower floor than
    # min_groundedness_score is reasonable: the eval set is intentionally
    # adversarial/broad, so a mean at or above the live per-answer bar
    # isn't expected.
    eval_min_groundedness_score: float = 0.6
    # A drop of more than this between the previous persisted run
    # (app/evaluation/results/latest.json) and the current one fails
    # `eval_runner.py --gate`.
    eval_regression_tolerance: float = 0.05

    # --- Evidence plane: model arbitration + calibrated confidence ---
    # Independent-provider verification (see agents/arbiter.py) only makes
    # an extra model call when critic_provider and validator_provider are
    # both explicitly set to two DIFFERENT providers -- see
    # arbiter._other_provider -- so this flag exists purely as an escape
    # hatch to disable that behavior outright (e.g. to save cost) without
    # having to unset either provider override.
    enable_arbitration: bool = True
    # Half-life (days) used by evaluation/confidence.py's source-freshness
    # component: a cited chunk this many days old contributes 0.5 to its
    # freshness score, decaying exponentially from there. Long by default
    # so ordinary documents aren't penalized just for being a few weeks
    # old -- this rewards genuinely fresh evidence over genuinely stale
    # evidence, not same-day uploads over yesterday's.
    confidence_freshness_half_life_days: float = 365.0
    # Floor for eval_runner.py's aggregate evidence_coverage metric (see
    # evaluation/metrics.py) -- mirrors eval_min_groundedness_score's role
    # for the groundedness metric.
    eval_min_evidence_coverage: float = 0.75

    @property
    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @field_validator(
        "max_query_chars",
        "max_upload_bytes",
        "top_k_retrieval",
        "top_k_after_rerank",
        "multi_query_count",
        "rrf_k",
        "max_context_chars",
        "max_upload_filename_chars",
        "max_documents",
        "max_chat_body_bytes",
        "cache_max_entries",
        "grading_cache_max_entries",
        "retrieval_max_workers",
        "grading_max_workers",
        "sql_max_attempts",
        "sql_row_limit",
        "predict_min_training_rows",
        "predict_max_training_rows",
        "auth_session_ttl_seconds",
        "auth_set_password_ttl_seconds",
        "auth_otp_length",
        "auth_otp_ttl_seconds",
        "auth_otp_max_attempts",
        "auth_reset_password_ttl_seconds",
        "auth_password_min_length",
        "auth_rate_limit_per_minute",
        "max_pdf_pages",
        "llm_max_attempts",
        "llm_circuit_breaker_failures",
        "llm_circuit_breaker_seconds",
        "ingestion_reconcile_stuck_after_seconds",
    )
    @classmethod
    def positive_ints(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value

    @field_validator(
        "cache_ttl_seconds",
        "grading_cache_ttl_seconds",
        "llm_timeout_seconds",
        "qdrant_timeout_seconds",
        "sql_timeout_seconds",
        "db_wait_timeout_seconds",
        "db_wait_interval_seconds",
        "confidence_freshness_half_life_days",
    )
    @classmethod
    def positive_floats(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("must be greater than zero")
        return value

    @field_validator("cache_similarity_threshold")
    @classmethod
    def similarity_threshold_in_range(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("must be in (0, 1]")
        return value

    @model_validator(mode="after")
    def _guard_against_insecure_production_defaults(self) -> "Settings":
        """Fail fast at startup instead of silently serving an insecure
        production deployment. Every value checked here has a safe,
        permissive default so local/dev installs (including the Termux
        single-user case this project was originally built for) are
        unaffected -- these checks only fire once `ENVIRONMENT=production`
        is set, at which point "it happened to still work" isn't good
        enough for values like auth or CORS.
        """
        if self.environment != "production":
            return self
        problems: list[str] = []
        if not self.auth_enabled:
            problems.append(
                "API_AUTH_TOKEN is not set. A production deployment must not "
                "accept unauthenticated write/query requests -- set a token."
            )
        if not self.require_user_auth:
            problems.append(
                "REQUIRE_USER_AUTH is false. A production deployment must not "
                "use the shared anonymous workspace -- set REQUIRE_USER_AUTH=true "
                "to enforce tenant-isolated user sessions."
            )
        default_db_marker = "postgresql+pg8000://postgres:postgres@127.0.0.1"
        if self.database_url.startswith(default_db_marker):
            problems.append(
                "DATABASE_URL is still the local development default. Set it "
                "to your production database before deploying."
            )
        if "*" in self.origins:
            problems.append(
                "ALLOWED_ORIGINS contains '*'. Credentialed CORS with a wildcard origin "
                "is unsafe -- list the exact frontend origin(s)."
            )
        if not self.resend_api_key.strip() and not self.smtp_host.strip():
            problems.append(
                "Neither RESEND_API_KEY nor SMTP_HOST is set. Without one of them, "
                "verification codes and password-reset links are only written to the "
                "application log, so anyone who can read the logs could take over "
                "accounts. Configure real outbound e-mail."
            )
        if self.allowed_origins.strip() == "http://localhost:5173":
            problems.append(
                "ALLOWED_ORIGINS is still the local Vite dev server default. "
                "Set it to your deployed frontend's real origin(s), or the "
                "browser app will be blocked by CORS -- or worse, this will "
                "be silently left open if a future change relaxes the default."
            )
        if not self.auth_jwt_secret.strip():
            problems.append(
                "AUTH_JWT_SECRET is not set. Without a fixed secret, session "
                "tokens are signed with a random value generated on process "
                "start, which invalidates every logged-in session on every "
                "restart/redeploy -- set a long random value."
            )
        if problems:
            raise ValueError(
                "Refusing to start with ENVIRONMENT=production and insecure "
                "default configuration:\n- " + "\n- ".join(problems)
            )
        return self

    def provider_config(self, provider: str) -> tuple[str, str, str]:
        """Return base URL, key, and default model for a provider."""
        if provider == "openai":
            return (
                self.ai_integrations_openai_base_url or self.openai_base_url,
                self.ai_integrations_openai_api_key or self.openai_api_key,
                self.openai_model,
            )
        if provider == "anthropic":
            return (
                self.ai_integrations_anthropic_base_url or self.anthropic_base_url,
                self.ai_integrations_anthropic_api_key or self.anthropic_api_key,
                self.claude_model,
            )
        if provider == "gemini":
            return (
                self.ai_integrations_gemini_base_url or self.gemini_base_url,
                self.ai_integrations_gemini_api_key or self.gemini_api_key,
                self.gemini_model,
            )
        return "", "", "local"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_auth_token.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
