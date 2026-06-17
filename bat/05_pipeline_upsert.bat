@echo off
REM 05 - Create or update the SageMaker Pipeline definition.
call "%~dp0_common.bat"

echo ============================================================
echo  Upserting SageMaker Pipeline: WeldDefectPipeline
echo ============================================================
%PY% -m pipeline.sagemaker_pipeline upsert
if errorlevel 1 (
    echo.
    echo [ERROR] Pipeline upsert failed.
    pause
    exit /b 1
)
echo.
echo [OK] Pipeline definition is live in SageMaker.
pause
