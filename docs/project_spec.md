# Project Spec — Proofline Self-Correcting Multi-Model RAG

## Goal
A retrieval-augmented generation system that:
1. Indexes both **text/PDF** and **image** content in a single shared vector space.
2. **Self-corrects** during answering: it grades its own retrieved context and its own
   drafted answer, and loops back to fix weak retrieval or hallucinated output instead
   of returning a bad answer on the first pass.
3. Surfaces that self-correction process live in the UI, and cites sources.

## Components
- **Ingestion**: text / PDF / image upload → chunking → CLIP embedding → Qdrant.
- **Retrieval**: planner-generated query variants → hybrid dense/lexical search →
  reciprocal rank fusion → cross-encoder rerank.
- **Grading (self-correction core)**:
  - Document relevance grading (per chunk, LLM judge).
  - Query rewriting when retrieval is weak.
  - Claim-level answer grading with citation indices and claim coverage.
  - Targeted answer repair when the validator finds unsupported claims.
- **Multi-model routing**: planner, generator, critic, and validator roles can use separate
  OpenAI-compatible, Anthropic, or Gemini endpoints, including Replit AI
  integration endpoints. Requests retry with backoff and open a circuit after
  repeated provider failures.
- **Orchestration**: a LangGraph state machine wires the above into a bounded loop
  (capped retries so it can't loop forever).
- **Frontend**: chat (with live agent-activity trace via WebSocket), history,
  knowledge base management, settings.
- **Evaluation**: `ragas` metrics (faithfulness, answer relevancy, context precision/recall)
  run against a fixed eval set to catch regressions.
- **Operations**: readiness/health probes, request IDs, bounded input validation,
  rate limiting, CORS allowlisting, upload size/type checks, structured quality
  metadata, query/model telemetry, and an explicit local degraded mode.

## Production boundaries
- Multi-user auth and tenant isolation should be enabled before exposing private
  corpora to multiple customer accounts.
- Fine-tuning the embedding or reranker models is not required for the first
  production release.
- Generation is streamed as pipeline activity; token-by-token model streaming
  can be added once provider cost and latency targets are measured.
