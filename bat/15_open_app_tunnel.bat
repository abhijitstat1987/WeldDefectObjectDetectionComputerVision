@echo off
REM ---------------------------------------------------------------------
REM  Open the Weld-Defect Ops UI through an SSM tunnel.
REM  Bypasses corporate proxy: traffic goes via HTTPS to ssm.us-east-1.amazonaws.com
REM  Requires: AWS CLI + Session Manager Plugin (run install_ssm_plugin.bat first).
REM ---------------------------------------------------------------------
setlocal
set "INSTANCE=i-0929e40b021a67314"
set "REGION=us-east-1"
set "LOCAL_PORT=8080"
set "REMOTE_PORT=80"

REM Sanity check: plugin installed?
where session-manager-plugin >NUL 2>&1
if errorlevel 1 (
    echo [ERROR] session-manager-plugin not on PATH.
    echo Run install_ssm_plugin.bat first ^(needs admin^), then re-open a new shell.
    pause
    exit /b 1
)

REM Fetch Basic-Auth password and show the user once.
for /f "delims=" %%P in ('aws ssm get-parameter --name "/weld-defect/ops-app/basic-auth-pass" --with-decryption --region %REGION% --query "Parameter.Value" --output text') do set "PW=%%P"

echo ============================================================
echo  Weld-Defect Ops UI - SSM tunnel
echo ============================================================
echo  Local URL : http://localhost:%LOCAL_PORT%/
echo  Username  : weldops
echo  Password  : %PW%
echo.
echo  Leave THIS window open while you use the app.
echo  Press Ctrl+C here to disconnect.
echo ============================================================
echo.

aws ssm start-session ^
    --target %INSTANCE% ^
    --document-name AWS-StartPortForwardingSession ^
    --parameters "portNumber=%REMOTE_PORT%,localPortNumber=%LOCAL_PORT%" ^
    --region %REGION%

endlocal
