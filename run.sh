#!/usr/bin/env bash
set -e

echo "==================================================="
echo "              Property AI Launcher"
echo "==================================================="

# 1. Check for Astral uv
if command -v uv &> /dev/null; then
    echo "[OK] Detected Astral 'uv' package manager."
    echo "Starting Streamlit app with uv..."
    echo ""
    uv run streamlit run main.py
    exit 0
fi

# 2. Check for python3
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Neither 'uv' nor 'python3' was found in PATH."
    echo "Please install Python 3.9+ or uv (https://astral.sh/uv)."
    exit 1
fi

# 3. Create or activate .venv
if [ ! -d ".venv" ]; then
    echo "[INFO] Creating virtual environment in .venv..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo "[INFO] Installing required dependencies..."
    pip install --upgrade pip -q
    pip install -r requirements.txt -q
else
    source .venv/bin/activate
fi

echo "[OK] Environment ready. Launching Property AI..."
echo ""
streamlit run main.py
