@echo off
title PhotoRestore AI Studio
cd /d "%~dp0"

echo ===================================================
echo        Starting PhotoRestore AI Studio
echo ===================================================

REM Check for scratch venv or local venv
if exist "C:\Users\walma\.gemini\antigravity-cli\brain\4f21906c-69f8-4cf6-aaff-99077feb25a8\scratch\venv\Scripts\python.exe" (
    set "PY_EXE=C:\Users\walma\.gemini\antigravity-cli\brain\4f21906c-69f8-4cf6-aaff-99077feb25a8\scratch\venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo Using Python: %PY_EXE%
echo.
echo Launching GUI server...
echo Local Access:    http://localhost:8501
echo Network Access:  http://0.0.0.0:8501
echo.

"%PY_EXE%" -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0

pause
