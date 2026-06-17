@echo off
REM 16 - Multi-model SCREEN (phase 1 of cost-optimized flow)
REM Submits one short SageMaker training job per model in config.yaml->models.
REM Runs sequentially (g4dn.xlarge training quota = 1 on this account).
call "%~dp0_common.bat"

echo ============================================================
echo  SCREEN: 5 models x ~10 epochs on managed Spot ml.g4dn.xlarge
echo ============================================================
%PY% -m scripts.screen_models %*
if errorlevel 1 (
    echo.
    echo [ERROR] screen_models failed.
    pause
    exit /b 1
)
echo.
echo [OK] Screen complete. Results: screen_results.json
pause
