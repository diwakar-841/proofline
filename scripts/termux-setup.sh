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

if [ ! -f .env ]; then
  cp .env.example .env
fi

# NOTE: .env is left exactly as copied from .env.example. This script used to rewrite it
# with three string replacements: two replaced a value with itself (no-ops left over from
# an older SQLite setup), and one forced LLM_PROVIDER=local, which made the app silently
# ignore any API key you added afterwards. LLM_PROVIDER=auto already falls back to the
# built-in local answerer when no key is configured.

cd "$ROOT/frontend"
# The original Replit-generated lockfile used an internal registry hostname
# that does not resolve from Android. The distributed lockfile uses npmjs.org,
# and this explicit flag protects installs if a user's global npm config points
# at a different registry.
npm install --registry=https://registry.npmjs.org/
echo "Termux setup complete. Start backend with: $ROOT/scripts/termux-run.sh"