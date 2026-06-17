@echo off
REM ============================================================================
REM  _common.bat  --  shared header sourced by every other .bat in this folder.
REM                  - puts the project root in PROJECT_ROOT
REM                  - activates a venv if it exists
REM                  - selects PY (python / py launcher)
REM                  - loads .env if present (so AWS_REGION etc. are exported)
REM
REM  Usage:  call "%~dp0_common.bat"
REM ============================================================================

REM Resolve project root (the parent of the bat\ directory)
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
cd /d "%PROJECT_ROOT%"

REM Activate venv if present
if exist "%PROJECT_ROOT%\.venv\Scripts\activate.bat" (
    call "%PROJECT_ROOT%\.venv\Scripts\activate.bat"
)

REM Pick a Python launcher
where python >nul 2>&1
if %ERRORLEVEL%==0 (
    set "PY=python"
) else (
    set "PY=py -3"
)

REM Load .env (KEY=VALUE per line, ignoring blanks and #-comments)
if exist "%PROJECT_ROOT%\.env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%PROJECT_ROOT%\.env") do (
        if not "%%A"=="" set "%%A=%%B"
    )
)

REM Make sure tqdm renders cleanly on Windows
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
