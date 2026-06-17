@echo off
REM 08 - Deploy the latest Approved model package to a SageMaker endpoint.
call "%~dp0_common.bat"

echo ============================================================
echo  Deploying latest Approved model to endpoint
echo  Progress bar will poll EndpointStatus until InService.
echo ============================================================
%PY% -m scripts.deploy %*
if errorlevel 1 (
    echo.
    echo [ERROR] Deployment failed.
    pause
    exit /b 1
)
echo.
echo [OK] Endpoint is InService.
pause
