"""FastAPI application entry point with production middleware and probes."""
from contextlib import asynccontextmanager
import logging
import re
import threading
import time
import uuid

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import settings
from app.db.session import engine, init_db
from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_auth import router as auth_router
from app.api.websocket import router as ws_router
from app.api.auth import require_api_key
from app.agents.llm import model_status
from app.rag.embeddings import embed_text
from app.rag.reranker import rerank
from app.rag.vector_store import get_vector_store
from app.agents.grader import grading_cache_stats
from app.graph.pipeline import cache_stats
from app.observability.metrics import observe_http_request, render_metrics

APP_VERSION = "3.0.0"


def _configure_logging() -> None:
    """Apply settings.log_level. Nothing did before, so the root logger stayed at
    WARNING and every INFO line -- including the dev-mode verification e-mail
    that is the only way to finish registration without an SMTP server -- was
    silently discarded."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    else:
        root.setLevel(level)
    # httpx logs every request URL at INFO; keep provider URLs out of the log.
    logging.getLogger("httpx").setLevel(logging.WARNING)


_configure_logging()
logger = logging.getLogger(__name__)
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _prewarm_models() -> None:
    """Load the CLIP embedding model and cross-encoder reranker once, in a
    background thread, right after startup.

    Both are lazy-loaded (see rag/model_loader.LazyModel), so whichever
    request happened to arrive first after a deploy or restart used to pay
    their full weights-load cost -- several seconds to tens of seconds for
    CLIP, depending on disk/network -- synchronously, inside that request.
    In practice that request was almost always a document upload, which is
    exactly the action a user is watching a spinner for. Combined with a
    host that spins down when idle (common on free-tier hosting) or a
    reverse-proxy timeout sitting in front of the app, that cold load could
    take long enough to look like the upload was hanging, or to be cut off
    entirely before it finished -- "sometimes it just doesn't upload".
    Doing the same load here, off the request path, means it has almost
    always already finished by the time a real user's file reaches the
    server. Run in a thread (not awaited by `lifespan`) so a slow model
    download never delays the app's own readiness.
    """
    try:
        embed_text("warmup")
    except Exception:
        logger.info("embedding model warmup skipped; hash-fallback embeddings will be used")
    try:
        rerank("warmup", [{"text": "warmup"}], top_k=1)
    except Exception:
        logger.info("reranker warmup skipped; lexical fallback reranking will be used")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # Force construction during startup so a production Qdrant misconfiguration
    # fails readiness immediately rather than on the first user query.
    get_vector_store()
    threading.Thread(target=_prewarm_models, name="model-prewarm", daemon=True).start()
    yield


app = FastAPI(
    title=settings.app_name,
    description="Evidence-first multi-model RAG with retrieval and answer self-correction.",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.include_router(chat_router)
app.include_router(documents_router)
app.include_router(auth_router)
app.include_router(ws_router)


def _metrics_path(request: Request) -> str:
    """Route *template* ("/api/documents/{document_id}"), not the raw URL.

    Labelling by raw path created a new Prometheus time series for every
    document/conversation id (both appear in URLs) and for every path a scanner
    probed -- unbounded label cardinality, i.e. unbounded memory. Requests that
    matched no route share one "unmatched" series.
    """
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


@app.middleware("http")
async def request_context(request: Request, call_next):
    started = time.perf_counter()
    # Echoed into logs and a response header, so accept only a short, plain token
    # from the client (log injection / unbounded header otherwise).
    supplied_id = request.headers.get("X-Request-ID", "")
    request_id = supplied_id if _REQUEST_ID_PATTERN.match(supplied_id) else f"req_{uuid.uuid4().hex}"
    try:
        response = await call_next(request)
    except Exception:
        elapsed = time.perf_counter() - started
        # This was previously swallowed with no logging at all, so a 500
        # here showed up in the uvicorn access log with no traceback
        # underneath it -- logger.exception grabs the current exception
        # info automatically, so this is the fix for "why did this fail"
        # going forward.
        logger.exception(
            "Unhandled error on %s %s (request_id=%s)",
            request.method,
            request.url.path,
            request_id,
        )
        if settings.metrics_enabled:
            observe_http_request(request.method, _metrics_path(request), 500, elapsed)
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Unexpected server error.", "request_id": request_id}},
            headers={"X-Request-ID": request_id},
        )
    elapsed = time.perf_counter() - started
    if settings.metrics_enabled:
        observe_http_request(request.method, _metrics_path(request), response.status_code, elapsed)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(round(elapsed * 1000, 2))
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=(), payment=()"
    if settings.environment == "production":
        # Only advertise HSTS once the deployment is actually expected to be
        # served over TLS -- sending it on a local/dev HTTP server would just
        # be a lie the browser then remembers for two years.
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    return response


# Registered AFTER request_context on purpose. Starlette wraps the most recently
# added middleware outermost, so CORS now wraps request_context: the JSON 500
# built there passes through CORS and carries its headers. With the old order
# the browser saw a CORS failure instead of the actual server error.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Request-ID", "X-User-Token"],
)


@app.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name, "version": APP_VERSION}


@app.get("/metrics")
def metrics():
    """Prometheus text-format exposition. Returns an empty body (still 200)
    if metrics are disabled or prometheus_client isn't installed -- see
    app/observability/metrics.py and requirements-observability.txt -- so a
    scraper hitting this before the optional dependency is installed gets a
    quiet no-op instead of a 404/500."""
    if not settings.metrics_enabled:
        return Response(content=b"", media_type="text/plain")
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


@app.get("/ready")
def ready():
    """Probe dependencies used by the request path."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        vector = get_vector_store().status()
        return {"status": "ready", "database": settings.database_url.split(":", 1)[0], "vector_store": vector}
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": type(exc).__name__},
        )


@app.get("/api/system/status", dependencies=[Depends(require_api_key)])
def system_status():
    return {
        "service": settings.app_name,
        "environment": settings.environment,
        "models": model_status(),
        "vector_store": get_vector_store().status(),
        "self_correction": {
            "retrieval_retries": settings.max_retrieval_retries,
            "generation_retries": settings.max_generation_retries,
            "groundedness_threshold": settings.min_groundedness_score,
            "retrieval_strategy": settings.retrieval_strategy,
            "multi_query_count": settings.multi_query_count,
            "claim_verification": True,
        },
        "security": {"api_auth_enabled": settings.auth_enabled},
        "cache": cache_stats(),
        "grading_cache": grading_cache_stats(),
        "rate_limit": {"backend": settings.rate_limit_backend, "per_minute": settings.rate_limit_per_minute},
    }
