"""Cross-encoder reranking with a lexical fallback for portable installs."""
import re

try:
    # ONNX cross-encoder via onnxruntime -- same rationale as embeddings.py's
    # switch to fastembed: no torch, a fraction of the memory of
    # sentence-transformers' CrossEncoder.
    from fastembed.rerank.cross_encoder import TextCrossEncoder
except ImportError:
    TextCrossEncoder = None

from app.config import settings
from app.rag.model_loader import LazyModel

_reranker = LazyModel(
    "reranker model",
    lambda: TextCrossEncoder(model_name=settings.reranker_model_name, threads=settings.onnx_threads),
)


def _model():
    if TextCrossEncoder is None:
        raise RuntimeError("ML reranking extras are not installed")
    return _reranker.get()


def _lexical(query: str, text: str) -> float:
    query_tokens = set(re.findall(r"\w+", query.lower()))
    text_tokens = set(re.findall(r"\w+", text.lower()))
    return len(query_tokens & text_tokens) / max(len(query_tokens), 1)


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    scoreable = [(i, c) for i, c in enumerate(candidates) if c.get("text")]
    if not scoreable:
        return candidates[:top_k]
    try:
        scores = list(_model().rerank(query, [c["text"] for _, c in scoreable]))
        for (i, _), score in zip(scoreable, scores):
            candidates[i]["rerank_score"] = float(score)
    except Exception:
        for i, candidate in scoreable:
            candidates[i]["rerank_score"] = _lexical(query, candidate["text"])
    for candidate in candidates:
        candidate.setdefault("rerank_score", candidate.get("score", 0.0))
    return sorted(candidates, key=lambda item: item["rerank_score"], reverse=True)[:top_k]