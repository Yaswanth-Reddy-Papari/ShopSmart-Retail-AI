@echo off
setlocal
set "ROOT=%~dp0.."
pushd "%ROOT%"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at venv\Scripts\python.exe
    popd
    exit /b 1
)
echo Starting ShopSmart Retail FastAPI Backend on http://127.0.0.1:8000 ...
"venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
popd
