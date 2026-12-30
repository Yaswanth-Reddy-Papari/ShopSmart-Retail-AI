@echo off
setlocal
set "SCRIPTS=%~dp0"
echo Launching ShopSmart Retail Platform (Backend + Frontend)...
start "ShopSmart Backend (FastAPI)" cmd /k call "%SCRIPTS%start_backend.bat"
timeout /t 3 /nobreak >nul
start "ShopSmart Frontend (Next.js)" cmd /k call "%SCRIPTS%start_frontend.bat"
echo.
echo Backend API : http://127.0.0.1:8000/docs
echo Frontend UI : http://localhost:3000
echo Close the opened terminal windows to stop the servers.
