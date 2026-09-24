#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pkg update -y
pkg install -y python nodejs

cd "$ROOT/backend"
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Install ML embeddings where compatible.
# Termux/Android currently has no matching onnxruntime wheel for the Python
# builds distributed there, so skip these optional extras instead of failing.
if [ -n "${TERMUX_VERSION:-}" ] || [ "$(uname -o 2>/dev/null || true)" = "Android" ]; then
  echo "Skipping optional ML embeddings: onnxruntime is not available for this Termux/Python build."
  echo "The backend will use deterministic hash embeddings."
elif ! python -m pip install -r requirements-ml.txt; then
  echo "Optional ML embeddings could not be installed on this Python build."
  echo "The backend will continue with deterministic hash embeddings."
fi

if [ ! -f .env ]; then
  cp .env.example .env
fi

# NOTE: .env is left exactly as copied from .env.example.
# LLM_PROVIDER=auto falls back to the built-in local answerer when no key
# is configured.

cd "$ROOT/frontend"
npm install --registry=https://registry.npmjs.org/

echo "Termux setup complete. Start backend with: $ROOT/scripts/termux-run.sh"