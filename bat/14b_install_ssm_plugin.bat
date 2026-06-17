@echo off
REM Installs the AWS SSM Session Manager Plugin (requires admin / UAC accept).
REM After install, open a NEW PowerShell window so PATH picks it up.
echo Installing AWS Session Manager Plugin via winget...
echo If a UAC prompt appears, click Yes.
echo.
winget install --id Amazon.SessionManagerPlugin --silent --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
    echo.
    echo winget install failed. Fallback: download MSI manually from
    echo   https://s3.amazonaws.com/session-manager-downloads/plugin/latest/windows/SessionManagerPluginSetup.exe
    echo and run as administrator.
)
echo.
pause
