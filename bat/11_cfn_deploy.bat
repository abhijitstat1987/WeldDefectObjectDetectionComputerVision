@echo off
REM ============================================================================
REM 11_cfn_deploy.bat  - Deploy the base CloudFormation stack
REM
REM Creates / updates:
REM   * KMS key + S3 data bucket          (weld-defect-detection-<suffix>)
REM   * ECR repository                    (weld-defect-detection-yolo)
REM   * SageMaker execution role          (SageMakerExecutionRole-<suffix>)
REM   * Retrain Lambda + EventBridge rule (weekly cron)
REM
REM Idempotency:
REM   * The first run creates a stable suffix (USERNAME + 4 random chars)
REM     and stores it in .cfn-suffix so subsequent re-runs hit the SAME
REM     bucket/role/repo names instead of generating new ones every time.
REM   * If a previous deploy failed and the stack is stuck in
REM     ROLLBACK_COMPLETE, the script auto-deletes it before redeploying.
REM   * After a successful deploy the stack outputs (bucket name, role ARN,
REM     ECR repo URI) are written back into .env so every downstream script
REM     and bat file immediately picks them up.
REM ============================================================================

call "%~dp0_common.bat"

if "%AWS_REGION%"=="" set "AWS_REGION=us-east-1"
set "STACK_NAME=weld-defect-base"
set "SUFFIX_FILE=%PROJECT_ROOT%\.cfn-suffix"

REM ---------------------------------------------------------------------------
REM 1. Resolve / persist the suffix used for unique resource naming.
REM ---------------------------------------------------------------------------
if exist "%SUFFIX_FILE%" (
    set /p SUFFIX=<"%SUFFIX_FILE%"
) else (
    set "SUFFIX=%USERNAME%%RANDOM%"
    > "%SUFFIX_FILE%" echo %SUFFIX%
    echo [info] Generated new stack suffix: %SUFFIX%
    echo [info] Saved to %SUFFIX_FILE% (delete it to force a fresh suffix)
)

REM Sanitize: lowercase + alphanumeric/hyphen only (S3 bucket names are strict)
for /f "delims=" %%S in ('powershell -NoProfile -Command "('%SUFFIX%' -replace '[^a-zA-Z0-9-]','').ToLower()"') do set "SUFFIX=%%S"

echo.
echo ============================================================
echo  Deploying CloudFormation stack: %STACK_NAME%
echo  Region   : %AWS_REGION%
echo  Account  : %AWS_ACCOUNT_ID%
echo  Suffix   : %SUFFIX%
echo ============================================================

REM ---------------------------------------------------------------------------
REM 2. Detect a stuck ROLLBACK_COMPLETE stack and delete it before redeploy.
REM    (A stack in ROLLBACK_COMPLETE cannot be updated - it must be deleted.)
REM ---------------------------------------------------------------------------
for /f "delims=" %%T in ('aws cloudformation describe-stacks --stack-name %STACK_NAME% --region %AWS_REGION% --query "Stacks[0].StackStatus" --output text 2^>nul') do set "STACK_STATUS=%%T"

if /I "%STACK_STATUS%"=="ROLLBACK_COMPLETE" (
    echo [warn] Existing stack is in ROLLBACK_COMPLETE - deleting before redeploy...
    aws cloudformation delete-stack --stack-name %STACK_NAME% --region %AWS_REGION%
    echo [info] Waiting for delete to complete...
    aws cloudformation wait stack-delete-complete --stack-name %STACK_NAME% --region %AWS_REGION%
    if errorlevel 1 (
        echo [ERROR] Failed to delete previous failed stack. Delete it manually in the AWS console and retry.
        pause
        exit /b 1
    )
    echo [OK] Previous failed stack removed.
)

REM ---------------------------------------------------------------------------
REM 3. Deploy / update the stack.
REM ---------------------------------------------------------------------------
aws cloudformation deploy ^
  --stack-name %STACK_NAME% ^
  --template-file infra/cloudformation.yaml ^
  --capabilities CAPABILITY_NAMED_IAM ^
  --parameter-overrides BucketSuffix=%SUFFIX% ^
  --region %AWS_REGION%

if errorlevel 1 (
    echo.
    echo [ERROR] CloudFormation deploy failed. Showing failed events:
    aws cloudformation describe-stack-events --stack-name %STACK_NAME% --region %AWS_REGION% ^
      --query "StackEvents[?contains(ResourceStatus, 'FAILED')].[LogicalResourceId, ResourceStatus, ResourceStatusReason]" ^
      --output table
    pause
    exit /b 1
)

REM ---------------------------------------------------------------------------
REM 4. Read stack outputs and write them back into .env so the rest of the
REM    pipeline (manifest upload, training, deployment, monitoring) sees the
REM    real bucket name and role ARN without manual editing.
REM ---------------------------------------------------------------------------
echo.
echo [info] Reading stack outputs...
for /f "delims=" %%B in ('aws cloudformation describe-stacks --stack-name %STACK_NAME% --region %AWS_REGION% --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue | [0]" --output text') do set "OUT_BUCKET=%%B"
for /f "delims=" %%R in ('aws cloudformation describe-stacks --stack-name %STACK_NAME% --region %AWS_REGION% --query "Stacks[0].Outputs[?OutputKey=='RoleArn'].OutputValue | [0]" --output text') do set "OUT_ROLE=%%R"
for /f "delims=" %%E in ('aws cloudformation describe-stacks --stack-name %STACK_NAME% --region %AWS_REGION% --query "Stacks[0].Outputs[?OutputKey=='EcrRepoUri'].OutputValue | [0]" --output text') do set "OUT_ECR=%%E"

echo   BucketName : %OUT_BUCKET%
echo   RoleArn    : %OUT_ROLE%
echo   EcrRepoUri : %OUT_ECR%

echo [info] Updating .env with stack outputs...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0_update_env.ps1" -EnvPath "%PROJECT_ROOT%\.env" -Bucket "%OUT_BUCKET%" -RoleArn "%OUT_ROLE%"
if errorlevel 1 (
    echo [WARN] Could not auto-update .env. Set these values manually:
    echo   S3_BUCKET=%OUT_BUCKET%
    echo   SAGEMAKER_ROLE_ARN=%OUT_ROLE%
)

echo.
echo [OK] Stack deployed. All outputs:
aws cloudformation describe-stacks --stack-name %STACK_NAME% ^
  --query "Stacks[0].Outputs" --region %AWS_REGION% --output table
pause
