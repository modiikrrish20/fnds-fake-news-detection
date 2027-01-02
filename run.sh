#!/usr/bin/env bash
set -euo pipefail

# Always execute from the FNDS project directory regardless of caller CWD
cd "$(dirname "$0")"

echo "======================================================================"
echo "   FNDS - Hybrid Fake News Detection System (Option A ~1B ML + AI)"
echo "======================================================================"
echo ""

if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 not found. Please install Python 3.10+."
    exit 1
fi

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "[ERROR] Python 3.10+ is required. Found: $(python3 --version 2>&1)"
    exit 1
fi

if [ ! -f "venv/bin/activate" ]; then
    echo "[1/3] Creating virtual environment (venv)..."
    python3 -m venv venv
    echo "      Virtual environment created."
fi

source venv/bin/activate

DEPS_STAMP="venv/.deps_installed"
if [ ! -f "$DEPS_STAMP" ] || [ "requirements.txt" -nt "$DEPS_STAMP" ] || [ "${1:-}" = "--update" ]; then
    echo "[2/3] Installing / updating dependencies..."
    python3 -m pip install --upgrade pip --quiet
    pip install -r requirements.txt

    echo "[3/3] Installing Playwright Chromium browser..."
    if ! playwright install chromium; then
        echo "[WARN] Playwright Chromium installation failed; URL JS fallback may be limited."
    fi
    touch "$DEPS_STAMP"
else
    echo "[2/3] Using existing venv (pass --update to reinstall dependencies)."
fi

FNDS_HOST="${HOST:-}"
FNDS_PORT="${PORT:-}"
if [ -f ".env" ]; then
    if [ -z "$FNDS_HOST" ]; then
        FNDS_HOST="$(grep -E '^HOST=' .env | tail -n 1 | cut -d= -f2- | tr -d '"\r'\'' ' || true)"
    fi
    if [ -z "$FNDS_PORT" ]; then
        FNDS_PORT="$(grep -E '^PORT=' .env | tail -n 1 | cut -d= -f2- | tr -d '"\r'\'' ' || true)"
    fi
fi
FNDS_HOST="${FNDS_HOST:-127.0.0.1}"
FNDS_PORT="${FNDS_PORT:-8000}"

echo ""
echo "======================================================================"
echo "  SUCCESS: Environment ready!"
echo "  Starting FNDS Server at: http://${FNDS_HOST}:${FNDS_PORT}"
echo "  Open your browser and navigate to http://${FNDS_HOST}:${FNDS_PORT}"
echo "  Press Ctrl+C to stop the server."
echo "======================================================================"
echo ""

exec python3 main.py
