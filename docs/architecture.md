# Architecture

## Data flow

```
                       ┌─────────────────────────┐
 upload (text/pdf/img) │   chunking.py            │
─────────────────────▶│  → embeddings.py (CLIP)  │──▶ Qdrant / durable JSON index
                       └─────────────────────────┘

 user question
       │
       ▼
 ┌───────────────────────────── LangGraph pipeline (graph/pipeline.py) ─────────────────────────────┐
 │                                                                                                    │
  │   plan 1..N ──▶ hybrid retrieve ──▶ RRF fuse ──▶ rerank ──▶ grade_documents ──▶ generate          │
 │      ▲               │                     │no (retries left)         ▲              │             │
 │      │               │                     ▼                          │              │             │
  │      └────────── transform_query ◀─────────┘                          │       claim-level validator│
  │                       ▲                                               │        │yes      │no        │
  │                       └───────────────────────────────────────────────┴────────┘   │        ▼        │
  │                                                                            END      │     repair     │
  │                                                                                     └───────┘        │
 └────────────────────────────────────────────────────────────────────────────────────────────────────┘
       │
       ▼
 answer + citations + trace ──▶ persisted to Postgres (db/models.py) ──▶ returned to frontend
```

## Model mesh and failure policy

Planner, generator, critic, and validator are separate logical roles. Each role
can point at a different provider through `*_PROVIDER` settings. The router
retries a provider with exponential backoff, opens a short circuit after
repeated errors, and uses the deterministic local extractor as a final
fail-soft path in auto mode. Local output is marked as degraded and never
presented as fully verified.

Retrieval is hybrid by default: semantic candidates from Qdrant (or the durable
local index) are fused with
transparent token-overlap candidates. The planner emits multiple query variants
so a single wording failure does not determine the result. The answer validator
checks each meaningful claim, and the repair edge edits only unsupported or
uncited material before the bounded loop ends.

## Why a shared CLIP embedding space?
Text and images are embedded by the same `clip-ViT-B-32` model into one 512-dim space,
stored in a single Qdrant collection with a `modality` payload field. This means a
text query can retrieve a relevant *image* chunk (and vice versa) without needing
separate indexes or a cross-modal translation step.

## Persistence and request boundaries

Postgres stores document, conversation, message, citation, and correction
metadata. Qdrant stores production vectors. When `VECTOR_STORE_MODE=memory` is
selected for a single-device install, vectors and payloads are persisted with
an atomic JSON replacement at `LOCAL_INDEX_PATH`; this is restart-safe but not a
multi-process or multi-tenant database. Uploads are read in bounded chunks,
SHA-256 deduplicated, and removed from the vector backend if the metadata
transaction cannot commit. An optional `API_AUTH_TOKEN` protects REST and
WebSocket data paths.

## Why LangGraph specifically?
The self-correction loop has real branching and retry logic (rewrite-and-retry on
weak retrieval, regenerate-or-rewrite on a bad answer, capped by retry counters).
LangGraph's `StateGraph` + conditional edges express that directly as a graph,
and `.stream()` gives the websocket layer a natural hook to report progress
per-node instead of only the final result.
