@echo off
REM 19 - DEPLOY WINNER to a Serverless Inference endpoint (phase 4).
REM Cost: $0 idle, pay-per-request. Cold-start ~10-30 s after 15 min idle.
call "%~dp0_common.bat"

echo ============================================================
echo  DEPLOY latest Approved model to Serverless endpoint
echo ============================================================
%PY% -m scripts.deploy_serverless %*
if errorlevel 1 (
    echo.
    echo [ERROR] deploy_serverless failed.
    pause
    exit /b 1
)
echo.
echo [OK] Serverless endpoint live.
pause
