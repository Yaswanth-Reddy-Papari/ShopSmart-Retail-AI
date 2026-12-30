@echo off
setlocal
set "ROOT=%~dp0..\frontend"
pushd "%ROOT%"
if not exist "node_modules" (
    echo [INFO] Installing frontend dependencies...
    call npm install
)
echo Starting ShopSmart Retail Next.js Frontend on http://localhost:3000 ...
call npm run dev
popd
