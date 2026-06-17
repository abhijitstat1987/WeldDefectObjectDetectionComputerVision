@echo off
REM 12 - FREE-TIER WORKAROUND: run YOLO training inside a SageMaker
REM      *Processing* job because Training-job quotas are 0 on a fresh
REM      AWS account but Processing quotas for ml.t3.xlarge default to 2.
REM      Use 07_train_sagemaker.bat once the proper training quota is
REM      approved.
call "%~dp0_common.bat"

echo ============================================================
echo  Launching Processing-as-Training job  (free-tier workaround)
echo  Instance : ml.t3.xlarge  (4 vCPU, 16 GB, $0.166/hr, quota OK)
echo  Cost     : ~$0.20 - $0.50 for a 30-epoch yolov8n run
echo ============================================================
%PY% -m scripts.train_via_processing %*
if errorlevel 1 (
    echo.
    echo [ERROR] Processing-as-Training job failed.
    pause
    exit /b 1
)
echo.
echo [OK] Job finished. The best.pt is in S3 under
echo      s3://%S3_BUCKET%/outputs/processing-trained/^<job-name^>/
pause
