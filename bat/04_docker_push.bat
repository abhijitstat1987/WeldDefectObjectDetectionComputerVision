@echo off
REM ============================================================================
REM 04_docker_push.bat  --  OPTIONAL
REM
REM The default pipeline uses SageMaker's pre-built PyTorch Deep Learning
REM Container (DLC), so there is NOTHING to build or push.  Only run this
REM script if you specifically want a custom container image (e.g. to bake in
REM heavy native libs that would slow down job start if pip-installed).
REM
REM See docker\Dockerfile and pipeline\sagemaker_pipeline.py for how to point
REM the estimator at your custom ECR image instead of the DLC.
REM ============================================================================
call "%~dp0_common.bat"

if "%AWS_ACCOUNT_ID%"=="" (
    echo [ERROR] AWS_ACCOUNT_ID is not set. Edit .env first.
    pause
    exit /b 1
)
if "%AWS_REGION%"=="" set "AWS_REGION=us-east-1"
if "%ECR_REPOSITORY%"=="" set "ECR_REPOSITORY=weld-defect-yolo"
if "%ECR_IMAGE_TAG%"=="" set "ECR_IMAGE_TAG=latest"

set "IMAGE_URI=%AWS_ACCOUNT_ID%.dkr.ecr.%AWS_REGION%.amazonaws.com/%ECR_REPOSITORY%:%ECR_IMAGE_TAG%"

echo ============================================================
echo  Building Docker image: %ECR_REPOSITORY%:%ECR_IMAGE_TAG%
echo ============================================================
docker build -t %ECR_REPOSITORY%:%ECR_IMAGE_TAG% -f docker/Dockerfile .
if errorlevel 1 ( echo [ERROR] docker build failed. & pause & exit /b 1 )

echo.
echo ============================================================
echo  Logging in to ECR
echo ============================================================
aws ecr get-login-password --region %AWS_REGION% ^
    | docker login --username AWS --password-stdin %AWS_ACCOUNT_ID%.dkr.ecr.%AWS_REGION%.amazonaws.com
if errorlevel 1 ( echo [ERROR] ECR login failed. & pause & exit /b 1 )

REM Create repo if missing (idempotent)
aws ecr describe-repositories --repository-names %ECR_REPOSITORY% --region %AWS_REGION% >nul 2>&1
if errorlevel 1 (
    aws ecr create-repository --repository-name %ECR_REPOSITORY% --region %AWS_REGION%
)

echo.
echo ============================================================
echo  Tagging and pushing
echo ============================================================
docker tag %ECR_REPOSITORY%:%ECR_IMAGE_TAG% %IMAGE_URI%
docker push %IMAGE_URI%
if errorlevel 1 ( echo [ERROR] docker push failed. & pause & exit /b 1 )

echo.
echo [OK] Pushed %IMAGE_URI%
pause
