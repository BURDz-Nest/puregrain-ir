@echo off
setlocal enabledelayedexpansion
title PureGrain IR Studio
cd /d "%~dp0"

echo ============================================================
echo               PureGrain IR (Image Restoration)
echo ============================================================
echo.

REM 1. Locate or create Python Environment
set "SCRATCH_VENV=C:\Users\walma\.gemini\antigravity-cli\brain\4f21906c-69f8-4cf6-aaff-99077feb25a8\scratch\venv"
set "LOCAL_VENV=%~dp0venv"

if exist "%LOCAL_VENV%\Scripts\python.exe" (
    set "PY_EXE=%LOCAL_VENV%\Scripts\python.exe"
    set "VENV_DIR=%LOCAL_VENV%"
) else if exist "%SCRATCH_VENV%\Scripts\python.exe" (
    set "PY_EXE=%SCRATCH_VENV%\Scripts\python.exe"
    set "VENV_DIR=%SCRATCH_VENV%"
) else (
    echo [*] Checking for system Python...
    where python >nul 2>&1
    if %errorlevel% neq 0 (
        echo [ERROR] Python is not installed or not in PATH!
        echo Please install Python 3.10+ from https://www.python.org/downloads/
        pause
        exit /b 1
    )

    echo [*] Creating local virtual environment in .\venv ...
    python -m venv venv
    set "PY_EXE=%LOCAL_VENV%\Scripts\python.exe"
    set "VENV_DIR=%LOCAL_VENV%"

    echo [*] Installing PyTorch with CUDA 12.6 acceleration...
    "%PY_EXE%" -m pip install --upgrade pip
    "%PY_EXE%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    if !errorlevel! neq 0 (
        echo [*] CUDA 12.6 wheels unavailable, trying CUDA 12.4...
        "%PY_EXE%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    )

    echo [*] Installing application dependencies...
    "%PY_EXE%" -m pip install -r requirements.txt
)

REM 2. Verify Streamlit is installed
"%PY_EXE%" -c "import streamlit" >nul 2>&1
if %errorlevel% neq 0 (
    echo [*] Installing requirements into environment...
    "%PY_EXE%" -m pip install -r requirements.txt
)

echo.
echo ============================================================
echo  Starting PureGrain IR Studio...
echo  Local URL:    http://localhost:8501
echo  Network URL:  http://0.0.0.0:8501
echo ============================================================
echo.

REM 3. Launch Streamlit server (auto-opens browser once ready; skips onboarding prompt)
"%PY_EXE%" -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --browser.serverAddress localhost --browser.serverPort 8501 --browser.gatherUsageStats false --server.headless false

pause
