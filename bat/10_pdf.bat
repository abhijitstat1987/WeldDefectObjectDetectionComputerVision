@echo off
REM 10 - Regenerate every docs\*.pdf from its matching docs\*.md
REM      (PROJECT_OVERVIEW, ARCHITECTURE, DEPLOYMENT_GUIDE, GUIDELINES, SETUP_GUIDE)
call "%~dp0_common.bat"

echo ============================================================
echo  Regenerating docs\SETUP_GUIDE.pdf
echo ============================================================
%PY% -m docs.generate_setup_pdf
if errorlevel 1 (
    echo.
    echo [ERROR] SETUP_GUIDE PDF generation failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Regenerating PROJECT_OVERVIEW / ARCHITECTURE / DEPLOYMENT_GUIDE / GUIDELINES
echo ============================================================
%PY% -m docs.generate_all_docs
if errorlevel 1 (
    echo.
    echo [ERROR] generate_all_docs failed.
    pause
    exit /b 1
)

echo.
echo [OK] All docs PDFs refreshed.
pause
