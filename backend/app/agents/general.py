"""
GeneralAgent: answers a question directly from the underlying model's own
knowledge, with no retrieval, no grading, and no self-correction loop.

This backs chat mode "general" (see api/routes_chat.py / api/websocket.py):
the user has explicitly asked for a normal, direct-API-style answer instead
of one grounded in the knowledge base, so this deliberately skips
RetrieverAgent/GraderAgent entirely rather than routing through the
text-RAG graph (graph/pipeline.py) with an empty context, which would just
produce WriterAgent's "no supporting evidence" refusal for every question.

Returned dict is shaped like graph.pipeline.GraphState so
OrchestratorAgent/websocket.py can persist and report it exactly like a
knowledge_base or hybrid turn (see citations_from_state, which reads the
"citations" key when present) -- "grounded"/"relevant"/"groundedness_score"
are always the honest, uninflated defaults below: nothing here was checked
against evidence, so nothing here should ever look verified.
"""
from __future__ import annotations

from app.agents.llm import LLMUnavailable, call_text, get_token_sink, last_model_call, stream_text
from app.memory import prompt_with_memory

GENERAL_SYSTEM = (
    "You are a knowledgeable, direct AI assistant. Answer the user's "
    "question as accurately and completely as you can, using your own "
    "general knowledge. This is a general-knowledge answer, not one "
    "grounded in any document collection -- never invent a bracketed "
    "citation like [1] or claim a source you don't actually have."
)

# Deliberately professional and appreciative rather than a bare error
# string: this is what the person actually sees when the underlying
# provider is down, so it should read like a considerate outage notice,
# not a stack trace. It still says plainly that nothing was answered.
GENERAL_UNAVAILABLE_MESSAGE = (
    "Thank you for your question, and for your patience. Our AI service "
    "is temporarily unavailable due to a technical issue on our end, so "
    "I'm unable to generate a response right now. Please try again in a "
    "few moments -- we appreciate your understanding."
)


class GeneralAgent:
    """Stateless, same reasoning as WriterAgent/RetrieverAgent/GraderAgent:
    a module-level singleton shared across concurrent requests must never
    stash per-call state on `self`."""

    def run(self, query: str, memory_context: str = "") -> dict:
        prompt = prompt_with_memory(query, memory_context)
        sink = get_token_sink()
        try:
            if sink is None:
                answer = call_text(GENERAL_SYSTEM, prompt, max_tokens=8192, role="generator")
            else:
                answer = stream_text(
                    GENERAL_SYSTEM, prompt, max_tokens=8192, role="generator",
                    on_token=lambda chunk: sink(chunk, "draft"),
                ).text
            model_calls = [{"role": "generator", "mode": "general", **last_model_call()}]
        except LLMUnavailable:
            answer = GENERAL_UNAVAILABLE_MESSAGE
            model_calls = [
                {
                    "role": "generator",
                    "mode": "general",
                    "provider": "local",
                    "model": "fail-closed-v1",
                    "latency_ms": 0,
                    "degraded": True,
                }
            ]

        return {
            "query": query,
            "original_query": query,
            "docs": [],
            "cited_docs": [],
            "citations": [],
            "valid_document_ids": None,
            "answer": answer,
            "retrieval_retries": 0,
            "generation_retries": 1,
            # Always false/zero on purpose -- a general-mode answer was
            # never checked against any evidence, so it must never be able
            # to render as "Fully grounded" (see TrustBadge on the frontend).
            "grounded": False,
            "relevant": False,
            "groundedness_score": 0.0,
            "critic_reason": "General mode: answered directly from the model's own knowledge, not verified against the knowledge base.",
            "claims": [],
            "claim_coverage": 0.0,
            "query_variants": [],
            "model_calls": model_calls,
            "correction_count": 0,
            "trace": [{"node": "general", "detail": "answered directly from general knowledge, without knowledge-base retrieval"}],
            "cache_hit": False,
        }
