#!/usr/bin/env bash
# One-command local setup & launcher for JalDrishti (macOS / Linux)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROFILE="${JALDRISHTI_PROFILE:-balanced}"
PORT="${PORT:-5500}"

if [ ! -d ".venv" ]; then
  echo "[JalDrishti] Creating virtual environment (.venv)..."
  python3 -m venv .venv
fi

if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  echo "[JalDrishti] Ensuring runtime dependencies are installed..."
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

export JALDRISHTI_PROFILE="$PROFILE"
export PORT="$PORT"

echo "[JalDrishti] Starting server at http://localhost:${PORT} (profile=${PROFILE})..."
exec .venv/bin/python api.py
