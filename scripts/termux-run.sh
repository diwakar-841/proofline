#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -x "$ROOT/backend/.venv/bin/python" ]; then
  echo "Run scripts/termux-setup.sh first." >&2
  exit 1
fi

cleanup() {
  # Never `kill 0`: with an unset PID that signals the whole process group, including this script.
  [ -n "${BACKEND_PID:-}" ] && kill "$BACKEND_PID" 2>/dev/null
  [ -n "${FRONTEND_PID:-}" ] && kill "$FRONTEND_PID" 2>/dev/null
  true
}
trap cleanup EXIT INT TERM

cd "$ROOT/backend"
. .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

cd "$ROOT/frontend"
npm run dev -- --host 0.0.0.0 --port 5173 &
FRONTEND_PID=$!

echo "Proofline is running:"
echo "  API:      http://127.0.0.1:8000"
echo "  Web UI:   http://127.0.0.1:5173"
wait "$BACKEND_PID" "$FRONTEND_PID"