@echo off
cd /d "%~dp0"
title AgroVision Line 04 - Setup and Launch
color 0A
echo ===================================================================
echo   AGROVISION LINE 04 - AUTO SETUP AND LAUNCH
echo ===================================================================
echo.

if not exist "requirements.txt" (
    echo [ERROR] requirements.txt was not found in this folder.
    pause
    exit /b 1
)

if not exist "best_tomato_cls_v2.onnx" (
    echo [ERROR] Model file best_tomato_cls_v2.onnx was not found.
    echo Please make sure you cloned/downloaded the full repository.
    pause
    exit /b 1
)

set "PYTHON_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3 --version >nul 2>&1
    if not errorlevel 1 set "PYTHON_CMD=py -3"
)
if not defined PYTHON_CMD (
    where python >nul 2>&1
    if not errorlevel 1 (
        python --version >nul 2>&1
        if not errorlevel 1 set "PYTHON_CMD=python"
    )
)
if not defined PYTHON_CMD (
    echo [ERROR] Python 3 was not found on this computer.
    echo Download and install Python 3.10+ from:
    echo   https://www.python.org/downloads/
    echo IMPORTANT: Check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment (.venv)...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment (.venv) found.
)

if /I "%~1"=="--reinstall" goto install_deps

".venv\Scripts\python.exe" -c "import fastapi, uvicorn, websockets, onnxruntime, cv2, pymodbus, numpy, PIL" >nul 2>&1
if not errorlevel 1 (
    echo [2/3] All required Python packages are already installed. Skipping pip install.
    goto launch_app
)

:install_deps
echo [2/3] Installing required packages from requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dependencies.
    echo Check your internet connection and try running setup_and_run.bat again.
    echo.
    pause
    exit /b 1
)

:launch_app
echo.
echo [3/3] Starting AgroVision Line 04...
".venv\Scripts\python.exe" run_system.py
echo.
pause
