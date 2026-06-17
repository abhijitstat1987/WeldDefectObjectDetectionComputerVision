@echo off
REM 03 - Upload images, labels, manifests and data.yaml to S3.
call "%~dp0_common.bat"

echo ============================================================
echo  Step 2 : Upload dataset + manifests to S3
echo ============================================================
%PY% -m scripts.upload_to_s3
if errorlevel 1 (
    echo.
    echo [ERROR] S3 upload failed (check AWS credentials and bucket name).
    pause
    exit /b 1
)
echo.
echo [OK] Upload complete.
pause
