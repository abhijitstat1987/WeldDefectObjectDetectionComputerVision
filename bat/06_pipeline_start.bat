@echo off
REM 06 - Start a fresh SageMaker Pipeline execution (CLOUD training path).
call "%~dp0_common.bat"

echo ============================================================
echo  Starting SageMaker Pipeline execution
echo  (Preprocess -> Train -> Evaluate -> Condition -> Register)
echo  Progress bar will track the pipeline status.
echo ============================================================
%PY% -m pipeline.sagemaker_pipeline start
if errorlevel 1 (
    echo.
    echo [ERROR] Pipeline execution failed.
    pause
    exit /b 1
)
echo.
echo [OK] Pipeline execution finished.
pause
