@echo off
REM ============================================================================
REM  start.bat -- main entry point for the Weld Defect Detection project.
REM
REM  Double-click this file (or run it from a terminal) to get an interactive
REM  menu that drives every step of the AWS pipeline. Each item dispatches to
REM  the matching script under bat\ which already shows its own progress bar.
REM ============================================================================

setlocal enableextensions
cd /d "%~dp0"

:MENU
cls
echo ================================================================
echo            WELD DEFECT DETECTION  -  PROJECT LAUNCHER
echo ================================================================
echo  ONE-TIME SETUP
echo    1.  Install Python dependencies
echo    2.  Deploy base AWS infrastructure  (CloudFormation)
echo    3.  Build and push Docker image     (OPTIONAL - pipeline uses pre-built PyTorch DLC)
echo.
echo  DATA
echo    4.  Generate manifests              (YOLO -> Ground Truth)
echo    5.  Upload dataset to S3
echo.
echo  TRAINING  (cloud, via SageMaker)
echo    6.  Upsert SageMaker Pipeline
echo    7.  Start SageMaker Pipeline        (Preprocess -> Train -> Register)
echo    8.  Stand-alone training job        (debug only)
echo   12.  Train via Processing job        (FREE-TIER: no training quota needed)
echo.
echo  MULTI-MODEL BENCHMARK (cost-optimized: Spot + screen-then-tune)
echo   16.  SCREEN 5 models                 (~10 ep each, sequential)
echo   17.  HPO top-N from screen           (Bayesian, 6 trials each)
echo   18.  SELECT winner + final train + REGISTER
echo   19.  DEPLOY winner to Serverless     (pay-per-request, $0 idle)
echo.
echo  DEPLOY ^& MONITOR
echo    9.  Deploy approved model           (real-time endpoint)
echo   10.  Enable Model Monitor
echo.
echo  DOCS
echo   11.  Regenerate SETUP_GUIDE.pdf
echo.
echo    0.  Exit
echo ----------------------------------------------------------------
set "CHOICE="
set /p "CHOICE=Select option: "

if "%CHOICE%"=="1"  call "%~dp0bat\01_setup.bat"             & goto MENU
if "%CHOICE%"=="2"  call "%~dp0bat\11_cfn_deploy.bat"        & goto MENU
if "%CHOICE%"=="3"  call "%~dp0bat\04_docker_push.bat"       & goto MENU
if "%CHOICE%"=="4"  call "%~dp0bat\02_generate_manifest.bat" & goto MENU
if "%CHOICE%"=="5"  call "%~dp0bat\03_upload_to_s3.bat"      & goto MENU
if "%CHOICE%"=="6"  call "%~dp0bat\05_pipeline_upsert.bat"   & goto MENU
if "%CHOICE%"=="7"  call "%~dp0bat\06_pipeline_start.bat"    & goto MENU
if "%CHOICE%"=="8"  call "%~dp0bat\07_train_sagemaker.bat"   & goto MENU
if "%CHOICE%"=="12" call "%~dp0bat\12_train_via_processing.bat" & goto MENU
if "%CHOICE%"=="16" call "%~dp0bat\16_screen_models.bat"        & goto MENU
if "%CHOICE%"=="17" call "%~dp0bat\17_run_hpo.bat"              & goto MENU
if "%CHOICE%"=="18" call "%~dp0bat\18_select_and_train_winner.bat" & goto MENU
if "%CHOICE%"=="19" call "%~dp0bat\19_deploy_serverless.bat"    & goto MENU
if "%CHOICE%"=="9"  call "%~dp0bat\08_deploy.bat"            & goto MENU
if "%CHOICE%"=="10" (
    set "BASELINE="
    set /p "BASELINE=Baseline S3 URI (s3://...): "
    call "%~dp0bat\09_monitor.bat" "%BASELINE%"
    goto MENU
)
if "%CHOICE%"=="11" call "%~dp0bat\10_pdf.bat"               & goto MENU
if "%CHOICE%"=="0"  goto END

echo.
echo Invalid choice: %CHOICE%
timeout /t 2 >nul
goto MENU

:END
endlocal
exit /b 0
