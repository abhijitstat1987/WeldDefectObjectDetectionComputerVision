@echo off
REM 09 - Enable SageMaker Model Monitor on the production endpoint.
call "%~dp0_common.bat"

if "%~1"=="" (
    echo Usage:  09_monitor.bat s3://bucket/path/baseline.csv
    pause
    exit /b 1
)

echo ============================================================
echo  Enabling Model Monitor + CloudWatch drift alarm
echo ============================================================
%PY% -m scripts.monitor --baseline-data-s3 %1
if errorlevel 1 (
    echo.
    echo [ERROR] Monitor setup failed.
    pause
    exit /b 1
)
echo.
echo [OK] Monitoring schedule active.
pause
