@echo off
REM 02 - Generate SageMaker Ground Truth manifests from YOLO labels.
call "%~dp0_common.bat"

echo ============================================================
echo  Step 1 : Generate manifests (train / valid / test)
echo ============================================================
%PY% -m scripts.generate_manifest --split all --output-dir manifests
if errorlevel 1 (
    echo.
    echo [ERROR] Manifest generation failed.
    pause
    exit /b 1
)
echo.
echo [OK] Manifests written under manifests\
pause
