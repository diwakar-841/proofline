FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
COPY requirements-qdrant.txt .
RUN pip install --no-cache-dir -r requirements-qdrant.txt
COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt
# Optional dependency for RATE_LIMIT_BACKEND=redis (app/api/rate_limit.py).
# Previously not installed here at all, so setting that env var in this image
# could never actually enable distributed rate limiting -- it silently fell
# back to the per-process limiter with no indication anything was wrong
# (see app/api/rate_limit.py's now-logged warning for that case). Installing
# it unconditionally costs one small pure-Python package; the app still
# works with RATE_LIMIT_BACKEND=memory (the default) either way.
COPY requirements-redis.txt .
RUN pip install --no-cache-dir -r requirements-redis.txt

COPY . .

# Run as an unprivileged user -- the base image defaults to root, which is
# unnecessary risk for a network-facing service and fails basic container
# security scanning in most production platforms (e.g. GKE Autopilot,
# OpenShift's restricted SCC) outright.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Lets an orchestrator (Docker/Compose/Kubernetes) detect a hung or
# not-yet-ready process instead of routing traffic to it -- backed by the
# same /health endpoint main.py already exposes for this purpose.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["sh", "-c", "python -m app.db.wait_for_db && alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
