@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where uv >nul 2>&1 || (
        echo Install uv first: winget install --id astral-sh.uv -e
        pause
        exit /b 1
    )
    uv sync --frozen --python 3.12 --no-dev --link-mode copy || goto failed
)
set PYTHONUTF8=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8521 --server.headless=false
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check README.md for setup and port settings.
pause
exit /b 1
