@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "OCR_WRAPPER=%~dp0run-video-ocr-kf8.cmd"
set /a JOB_COUNT=0, SUCCESS_COUNT=0, FAILED_COUNT=0

rem ================================================================
rem EDIT ONLY THE JOB LIST BELOW.
rem Copy this file to run_ocr_batch.local.cmd before adding your paths.
rem call :run "D:\Media\clip01.mp4" "D:\Media\clip01.ocr.json"
rem END OF JOB LIST. Usually nothing below needs to be changed.
rem ================================================================

goto :summary

:summary
echo.
echo [KF8 BATCH] Complete: total=%JOB_COUNT% success=%SUCCESS_COUNT% failed=%FAILED_COUNT%
if %JOB_COUNT% EQU 0 (
  echo [KF8 BATCH] No enabled jobs. Remove "rem " from a sample line or add call :run lines.
  exit /b 2
)
if %FAILED_COUNT% GTR 0 exit /b 1
exit /b 0

:run
set /a JOB_COUNT+=1
set "SOURCE_VIDEO=%~1"
set "OUTPUT_JSON=%~2"
echo.
echo [KF8 BATCH] Job %JOB_COUNT%
echo [KF8 BATCH] Source: %SOURCE_VIDEO%
echo [KF8 BATCH] Output: %OUTPUT_JSON%
if not exist "%OCR_WRAPPER%" (
  echo [KF8 BATCH] ERROR: GPU OCR wrapper not found: %OCR_WRAPPER%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if not exist "%SOURCE_VIDEO%" (
  echo [KF8 BATCH] ERROR: source video not found.
  set /a FAILED_COUNT+=1
  exit /b 0
)
if exist "%OUTPUT_JSON%" (
  echo [KF8 BATCH] ERROR: output already exists; it will not be overwritten.
  set /a FAILED_COUNT+=1
  exit /b 0
)
call "%OCR_WRAPPER%" "%SOURCE_VIDEO%" --output "%OUTPUT_JSON%" --tracking-mode keyframes --motion-profile smooth --sample-step-frames 1 --ocr-scale 1.0 --det-normalization lut
if errorlevel 1 (
  echo [KF8 BATCH] FAILED: %SOURCE_VIDEO%
  set /a FAILED_COUNT+=1
) else (
  echo [KF8 BATCH] OK: %OUTPUT_JSON%
  set /a SUCCESS_COUNT+=1
)
exit /b 0
