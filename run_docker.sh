#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "==================================================================="
echo "  AGROVISION LINE 04 - DOCKER BUILD AND LAUNCH"
echo "==================================================================="
echo

if ! command -v docker >/dev/null 2>&1; then
    echo "[ERROR] Docker was not found on this machine."
    echo "Please install Docker Engine or Docker Desktop first."
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "[ERROR] Docker daemon is not running."
    echo "Please start Docker Desktop (or the docker service) and try again."
    exit 1
fi

echo "[1/3] Building and starting the container (first run downloads packages)..."
docker compose up --build -d

echo
echo "[2/3] Waiting for services to initialize..."
sleep 4

echo "[3/3] Opening AgroVision SCADA HMI in your browser..."
if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:8000/" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
    open "http://localhost:8000/" >/dev/null 2>&1 || true
fi

echo
echo "==================================================================="
echo "  CONTAINER IS RUNNING!"
echo "    - Web HMI:        http://localhost:8000/"
echo "    - WebSocket API:  ws://localhost:8000/ws"
echo "    - Modbus TCP PLC: localhost:5020"
echo
echo "  Press Ctrl+C to stop watching logs (container keeps running)."
echo "  To stop and remove the container, run: docker compose down"
echo "==================================================================="
echo
docker compose logs -f
