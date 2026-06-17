@echo off
REM 01 - Install local Python dependencies.
call "%~dp0_common.bat"

echo ============================================================
echo  Installing Python dependencies (requirements.txt)
echo ============================================================
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] pip install failed.
    pause
    exit /b 1
)
echo.
echo [OK] All dependencies installed.
pause
