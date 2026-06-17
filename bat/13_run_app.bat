@echo off
REM 13 - Launch the local Ops UI (Express backend on :5174 + Vite frontend on :5173)
REM      First run installs npm deps automatically.
call "%~dp0_common.bat"

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not on PATH.
    echo Install Node 18+ from https://nodejs.org and re-run.
    pause & exit /b 1
)

echo ============================================================
echo  Weld-Defect Ops UI
echo  Backend  : http://localhost:5174  (proxies AWS via your default creds)
echo  Frontend : http://localhost:5173  (open this in your browser)
echo ============================================================

REM --- install backend deps if needed ---
if not exist "%PROJECT_ROOT%\app\server\node_modules" (
    echo Installing backend dependencies...
    pushd "%PROJECT_ROOT%\app\server" && call npm install || (popd & exit /b 1)
    popd
)

REM --- install frontend deps if needed ---
if not exist "%PROJECT_ROOT%\app\web\node_modules" (
    echo Installing frontend dependencies...
    pushd "%PROJECT_ROOT%\app\web" && call npm install || (popd & exit /b 1)
    popd
)

REM --- start both processes in new terminals so we can Ctrl-C each ---
echo.
echo Starting backend (new window)...
start "weld-ops-server" cmd /k "cd /d %PROJECT_ROOT%\app\server && npm start"

echo Starting frontend (new window)...
start "weld-ops-web" cmd /k "cd /d %PROJECT_ROOT%\app\web && npm run dev"

echo.
echo Done. Open http://localhost:5173 in your browser.
echo Close the two new console windows to stop the app.
pause
