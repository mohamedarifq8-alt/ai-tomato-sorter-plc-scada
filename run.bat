@echo off
cd /d "%~dp0"
title AgroVision Line 04 - Industrial Sorting Digital Twin
color 0A
echo ===================================================================
echo     AGROVISION LINE 04 - AI VISION AND SOFT-PLC DIGITAL TWIN
echo ===================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    echo Starting system via existing virtual environment...
    ".venv\Scripts\python.exe" run_system.py
    echo.
    pause
    exit /b %errorlevel%
)

echo Virtual environment not found. Launching automatic setup...
echo.
call "%~dp0setup_and_run.bat"
