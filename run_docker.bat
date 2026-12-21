@echo off
cd /d "%~dp0"
title AgroVision Line 04 - Docker Builder and Launcher
color 0B
echo ===================================================================
echo   AGROVISION LINE 04 - DOCKER BUILD AND LAUNCH
echo ===================================================================
echo.

where docker >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker was not found on this computer.
    echo Please install Docker Desktop from:
    echo   https://www.docker.com/products/docker-desktop/
    echo Then reopen this script.
    echo.
    pause
    exit /b 1
)

docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is installed, but the Docker daemon is not running.
    echo Please start Docker Desktop and wait until it shows "Running",
    echo then run this script again.
    echo.
    pause
    exit /b 1
)

echo [1/3] Building and starting the container (first run downloads packages)...
docker compose up --build -d
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to build or start the Docker container.
    echo Check your internet connection and disk space, then try again.
    echo.
    pause
    exit /b 1
)

echo.
echo [2/3] Waiting for services to initialize...
timeout /t 4 /nobreak >nul

echo [3/3] Opening AgroVision SCADA HMI in your browser...
start "" "http://localhost:8000/"

echo.
echo ===================================================================
echo   CONTAINER IS RUNNING!
echo     - Web HMI:        http://localhost:8000/
echo     - WebSocket API:  ws://localhost:8000/ws
echo     - Modbus TCP PLC: localhost:5020
echo.
echo   Press Ctrl+C to stop watching logs (container keeps running).
echo   To stop and remove the container, run: docker compose down
echo ===================================================================
echo.
docker compose logs -f
pause
