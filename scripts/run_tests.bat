@echo off
setlocal
set "ROOT=%~dp0.."
pushd "%ROOT%"
echo Running Python pytest suite...
"venv\Scripts\python.exe" -m pytest -v
set "PY_RC=%ERRORLEVEL%"
echo.
echo Running Frontend TypeScript, ESLint, and Build checks...
pushd "%ROOT%\frontend"
call npm run typecheck
set "TS_RC=%ERRORLEVEL%"
call npm run lint
set "LINT_RC=%ERRORLEVEL%"
popd
popd
echo.
echo Summary: pytest=%PY_RC% | typecheck=%TS_RC% | lint=%LINT_RC%
if not "%PY_RC%"=="0" exit /b %PY_RC%
if not "%TS_RC%"=="0" exit /b %TS_RC%
if not "%LINT_RC%"=="0" exit /b %LINT_RC%
exit /b 0
