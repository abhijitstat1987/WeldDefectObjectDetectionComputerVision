@echo off
REM 07 - One-off SageMaker training job (debug / quick run).
REM      For the production training path use 06_pipeline_start.bat instead.
call "%~dp0_common.bat"

echo ============================================================
echo  Launching stand-alone SageMaker Training Job
echo  Progress bar will poll TrainingJobStatus every 20s.
echo ============================================================
%PY% -m scripts.train_sagemaker %*
if errorlevel 1 (
    echo.
    echo [ERROR] Training job failed.
    pause
    exit /b 1
)
echo.
echo [OK] Training job finished.
pause
