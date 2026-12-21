#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "==================================================================="
echo "  AGROVISION LINE 04 - AUTO SETUP AND LAUNCH"
echo "==================================================================="
echo

if [[ ! -f "requirements.txt" ]]; then
    echo "[ERROR] requirements.txt was not found in this folder."
    exit 1
fi

if [[ ! -f "best_tomato_cls_v2.onnx" ]]; then
    echo "[ERROR] Model file best_tomato_cls_v2.onnx was not found."
    echo "Please make sure you cloned/downloaded the full repository."
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 was not found. Please install Python 3.10+ first."
    exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    python3 -m venv .venv
else
    echo "[1/3] Virtual environment (.venv) found."
fi

if [[ "${1:-}" == "--reinstall" ]] || ! .venv/bin/python -c "import fastapi, uvicorn, websockets, onnxruntime, cv2, pymodbus, numpy, PIL" >/dev/null 2>&1; then
    echo "[2/3] Installing required packages from requirements.txt..."
    .venv/bin/python -m pip install -r requirements.txt
else
    echo "[2/3] All required Python packages are already installed. Skipping pip install."
fi

echo
echo "[3/3] Starting AgroVision Line 04..."
exec .venv/bin/python run_system.py
