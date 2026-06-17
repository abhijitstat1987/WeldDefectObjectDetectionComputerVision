@echo off
REM 14 - Deploy the Ops UI (React + Express) to AWS EC2.
REM      Provisions a t3.micro + Elastic IP via CloudFormation, builds the
REM      React frontend, packages everything, uploads to S3, the EC2 box
REM      pulls it down on boot and runs the Express server behind nginx.
call "%~dp0_common.bat"

where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is required to build the React frontend.
    pause & exit /b 1
)

echo ============================================================
echo  Deploying Ops UI to AWS  (CloudFormation stack: weld-defect-ops-app)
echo  Instance : t3.micro  ^(free-tier eligible^)
echo  Cost     : ~$8/mo on-demand, FREE for the first 12 months on a new account
echo  URL      : printed at the end (you'll also need the Basic-Auth credentials)
echo ============================================================

%PY% -m scripts.deploy_app %*
if errorlevel 1 (
    echo.
    echo [ERROR] Deploy failed. See messages above.
    pause
    exit /b 1
)
pause
