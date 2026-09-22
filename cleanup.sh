#!/usr/bin/env bash
# Removes generated/build artifacts that ended up in the project tree
# before .gitignore existed. Safe to run repeatedly.
#
# Usage: run from the project root (the directory this file lives in):
#   bash cleanup.sh
set -euo pipefail
cd "$(dirname "$0")"

targets=(
  "backend/.venv"
  "frontend/node_modules"
  "frontend/dist"
)

echo "Removing generated directories:"
for t in "${targets[@]}"; do
  if [ -e "$t" ]; then
    echo "  rm -rf $t"
    rm -rf "$t"
  fi
done

echo "Removing __pycache__ / *.pyc:"
find . -type d -name "__pycache__" -not -path "./backend/.venv/*" -print -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -print -delete 2>/dev/null || true

if [ -d .git ]; then
  echo
  echo "Git repo detected -- also untracking these from git history's index"
  echo "(the .gitignore added alongside this script prevents them from"
  echo "being re-added; this only stops tracking, it does not touch history):"
  git rm -r --cached backend/.venv 2>/dev/null || true
  git rm -r --cached frontend/node_modules 2>/dev/null || true
  git rm -r --cached frontend/dist 2>/dev/null || true
  find . -name "__pycache__" -not -path "./backend/.venv/*" -exec git rm -r --cached {} + 2>/dev/null || true
  echo
  echo "Review with 'git status', then commit:"
  echo "  git commit -m \"Stop tracking build artifacts\""
else
  echo
  echo "No .git directory found here -- nothing to untrack, just deleted"
  echo "the artifacts from disk. Initialize git (git init) before your"
  echo "first commit and .gitignore will keep these out from the start."
fi

echo
echo "Done."
