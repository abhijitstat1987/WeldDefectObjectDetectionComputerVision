@echo off
REM 17 - HYPERPARAMETER TUNING (phase 2 of cost-optimized flow)
REM Runs SageMaker HyperparameterTuner on the top-N models from screen_results.json
REM (N = hpo.screen.keep_top_n in config.yaml).
call "%~dp0_common.bat"

echo ============================================================
echo  HPO: top-N models x 6 Bayesian trials on managed Spot
echo ============================================================
%PY% -m scripts.hpo_launch %*
if errorlevel 1 (
    echo.
    echo [ERROR] hpo_launch failed.
    pause
    exit /b 1
)
echo.
echo [OK] HPO complete. Results: hpo_results.json
pause
