@echo off
REM 18 - SELECT WINNER + FINAL TRAIN + REGISTER (phase 3)
REM Picks the best model from hpo_results.json, runs a final full-budget
REM training with its best hyperparameters, and registers in Model Registry.
call "%~dp0_common.bat"

echo ============================================================
echo  SELECT + FINAL TRAIN of best model (then register if mAP OK)
echo ============================================================
%PY% -m scripts.select_best --register %*
if errorlevel 1 (
    echo.
    echo [ERROR] select_best failed.
    pause
    exit /b 1
)
echo.
echo [OK] Winner trained + registered. See winner.json
pause
