# Proofline RAG

A self-correcting, multi-modal RAG service: FastAPI + LangGraph backend,
React frontend. Retrieval and answers are graded and repaired inside a
bounded correction loop before anything is returned, and tabular (CSV)
uploads get a separate SQL-backed answer path instead of being forced
through passage retrieval. Originally built to run on Termux (Android).

## Architecture

```
frontend/   React + Vite. Talks to the backend over WebSocket (chat) and
            REST (history, documents, settings).
backend/
  app/main.py           FastAPI app, middleware, health/readiness/metrics
  app/graph/pipeline.py  The LangGraph self-correction graph + semantic
                          answer cache in front of it
  app/agents/            retriever, grader, writer, orchestrator, and the
                          structured (SQL) query agent
  app/rag/                chunking, embeddings, vector store (Qdrant),
                          reranker, structured (SQLite) store
  app/api/                REST routes, the /ws/chat websocket, auth,
                          rate limiting
  app/db/                 SQLAlchemy models/session (Postgres via pg8000)
  app/cache/               thread-safe TTL/LRU and semantic caches
  app/observability/       optional Prometheus metrics
  migrations/               Alembic migrations (see below)
```

### Two ways to talk to the backend, both supported on purpose

- **`POST /api/chat`** (`app/api/routes_chat.py`) — synchronous REST. Good
  for scripts, other services, or any client that just wants a final
  answer and doesn't need to show live progress.
- **`/ws/chat`** (`app/api/websocket.py`) — streams each graph node
  ("retrieving", "grading", "rewriting query", ...) as it happens. This is
  what the bundled frontend uses, so the UI can show a live correction
  trace instead of a blank screen while the graph runs.

Both go through the same `OrchestratorAgent`, persist to the same
`Conversation`/`Message` tables, and share one rate limiter keyed by
client IP — a client can't dodge the REST throttle by switching to the
socket. Pick whichever channel fits your client; there's no need to build
both into a new integration unless you also want live progress.

### Conversation memory

Chat is memory-aware within each conversation. Before answering a new turn,
the backend reads a small, bounded tail of that conversation's persisted
messages and supplies it as context to the general, knowledge-base, hybrid,
SQL, and prediction routes. This makes follow-ups such as “what about the
previous one?” work without adding a vector database, a second memory service,
or an ever-growing prompt. Memory is conversation-scoped rather than
universal across all chats, which avoids carrying private context into a new
chat.

The defaults are lightweight and can be tuned with `MEMORY_ENABLED`,
`MEMORY_MAX_MESSAGES`, `MEMORY_MAX_CHARS`, and
`MEMORY_MAX_MESSAGE_CHARS`.

## Setup

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r requirements-server.txt
cp .env.example .env   # then fill in at least one LLM provider's API key

# Schema: prefer a real migration over the startup fallback (see below)
alembic upgrade head

uvicorn app.main:app --reload
```

Optional extras, install as needed:

```bash
pip install -r requirements-ml.txt            # real CLIP embeddings + reranker
pip install -r requirements-qdrant.txt         # Qdrant client (VECTOR_STORE_MODE=qdrant)
pip install -r requirements-observability.txt  # Prometheus /metrics
pip install -r requirements-evaluation.txt     # ragas eval harness
```

Without `requirements-ml.txt`, embeddings fall back to a deterministic
hashing scheme (see `app/rag/embeddings.py`) — the app still runs, just
without real semantic similarity. Without `requirements-qdrant.txt` or a
reachable Qdrant, set `VECTOR_STORE_MODE=memory` to use the in-memory/
local-file vector store instead.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Set `VITE_API_URL` (and `VITE_API_TOKEN` if `API_AUTH_TOKEN` is set on the
backend) in a `.env` file under `frontend/` if the backend isn't on
`http://localhost:8000`.

### Database migrations

Schema lives in `app/db/models.py` and is tracked by Alembic under
`migrations/`. `alembic upgrade head` targets whatever `DATABASE_URL` is
set to (via `app/config.py`) — there's nothing to edit in `alembic.ini`
itself.

`init_db()` (`app/db/session.py`) still runs `create_all` plus a few
ad-hoc `ALTER TABLE` calls at startup as a zero-friction fallback for
local/dev/Termux installs that never run Alembic. If your database is
already running with those startup patches applied and you're adopting
Alembic now, mark it as caught up instead of replaying the migration:

```bash
alembic stamp head
```

For anything beyond local development, prefer `alembic upgrade head` as
an explicit deploy step and treat `init_db()`'s patching purely as a dev
convenience.

### Tests

```bash
cd backend
pytest
```

The suite is entirely hermetic — no real Postgres, Qdrant, or LLM
provider required. Routing/caching/config logic is tested directly
against plain dicts and fakes rather than through a live FastAPI/DB
stack; see the docstrings in `tests/test_pipeline_routing.py` and
`tests/test_websocket.py` for why.

## Multi-user tenant isolation

`User`/`AuthChallenge` (register/login/verify/reset, see
`app/api/routes_auth.py`) previously existed alongside `Document` and
`Conversation` tables that had no owner column at all -- any two logged-in
accounts shared one knowledge base and one chat history. `Document` and
`Conversation` now carry a nullable `user_id` (migration
`0003_tenant_isolation`, `app/db/models.py`):

- `NULL` means the shared/anonymous local workspace this project has
  always used for a single-user/Termux install with no accounts enabled.
- A request authenticated with a session token (`X-User-Token` header, or
  a `user_token` query parameter for the websocket) is scoped strictly to
  that account's own documents and conversations -- upload, list, delete,
  chat, and conversation history all filter on this column
  (`app/api/routes_documents.py`, `app/api/routes_chat.py`,
  `app/api/websocket.py`, `app/agents/orchestrator.py`). Retrieval itself
  is isolated too, since the same `valid_document_ids` set that already
  guaranteed a deleted document can never be surfaced now also excludes
  every other account's documents.
- A session token that's present but invalid (expired/tampered) is a hard
  401, never a silent fallback to the anonymous workspace.

See `app/api/auth.get_current_user_optional` (REST) and
`app/api/auth.websocket_user` (`/ws/chat`).

## Configuration

All configuration is environment-driven (`app/config.py`, loaded from
`.env`). See `.env.example` for the full list. A few worth knowing about
specifically:

- `ENVIRONMENT=production` fails startup fast if `API_AUTH_TOKEN`,
  `DATABASE_URL`, or `ALLOWED_ORIGINS` are still at insecure local
  defaults — see `Settings._guard_against_insecure_production_defaults`.
- `VECTOR_STORE_MODE` (`qdrant` | `memory`) and `RATE_LIMIT_BACKEND`
  (`memory` | `redis`) both fail open to the simpler in-process option if
  the real backend is unreachable/unconfigured, rather than taking the
  app down.
- `RETRIEVAL_STRATEGY` (`hybrid` | `dense` | `lexical`) controls how
  retrieval combines dense and lexical search.

## Observability

`GET /metrics` exposes Prometheus text-format metrics (HTTP request
latency, LLM call counts/latency by role+provider, cache hit rate, rate
limiter decisions) when `requirements-observability.txt` is installed and
`METRICS_ENABLED=true` (the default). Without the optional dependency it
still returns 200 with an empty body instead of erroring.

## Evaluation

`python -m app.evaluation.ragas_eval` runs the pipeline against
`app/evaluation/eval_dataset.json` and scores it with
[ragas](https://github.com/explodinggradients/ragas) (faithfulness,
answer relevancy, context precision/recall). Useful as a regression check
after changing prompts, chunking, or the reranker. Requires
`requirements-evaluation.txt`.
