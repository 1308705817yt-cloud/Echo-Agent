@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "HARNESS_LIVE=0"
set "HARNESS_ADMIN_TOKEN="
set "REDIS_URL="
set "LOCAL_EMBED_MODEL="
set "PROMPT_VERSION=v3"
set "HARNESS_BGE=0"
set "HARNESS_DB=.harness/service.sqlite"
set "LANGSMITH_TRACING=false"
set "LANGCHAIN_TRACING_V2=false"
if not exist ".venv-win\Scripts\python.exe" (
    python -m venv .venv-win
    if errorlevel 1 goto failed
)
".venv-win\Scripts\python.exe" -c "import langgraph.graph,fastapi,uvicorn" 2>nul
if errorlevel 1 (
    ".venv-win\Scripts\python.exe" -m pip install --no-cache-dir --disable-pip-version-check -r requirements.lock
    if errorlevel 1 goto failed
)
echo Open http://127.0.0.1:8765/ after startup. Press Ctrl+C to stop.
set "DEMO_MODE="
if /I "%~1"=="--demo" set "DEMO_MODE=--demo"
".venv-win\Scripts\python.exe" -X utf8 -m harness %DEMO_MODE%
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. Check Python 3.11, dependencies and port 8765.
pause
exit /b 1
