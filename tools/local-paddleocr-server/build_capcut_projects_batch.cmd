@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem CapCut must be closed before running this batch.
rem Change this one path if you want to use a different CapCut style template.
set "TEMPLATE_PROJECT=%LOCALAPPDATA%\CapCut\User Data\Projects\com.lveditor.draft\sr14_end"
set "CAPCUT_PROJECT_ROOT=%LOCALAPPDATA%\CapCut\User Data\Projects\com.lveditor.draft"
set "BACKGROUND_COVER_MODE=compact"
set "PROJECT_BUILDER=%~dp0build_capcut_project.py"
set "PROJECT_PYTHON=%~dp0..\..\.venvs\control\Scripts\python.exe"
if defined OPENREEL_PROJECT_PYTHON set "PROJECT_PYTHON=%OPENREEL_PROJECT_PYTHON%"
if not defined PROJECT_PYTHON if exist "%~dp0.venv\Scripts\python.exe" set "PROJECT_PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined PROJECT_PYTHON if exist "%~dp0..\..\..\..\.venv-libretranslate\Scripts\python.exe" set "PROJECT_PYTHON=%~dp0..\..\..\..\.venv-libretranslate\Scripts\python.exe"
if not defined PROJECT_PYTHON set "PROJECT_PYTHON=python"
set /a JOB_COUNT=0, SUCCESS_COUNT=0, FAILED_COUNT=0

rem ================================================================
rem EDIT ONLY THE JOB LIST BELOW.
rem Copy this file to build_capcut_projects_batch.local.cmd before adding paths.
rem call :build "D:\Media\clip01.ocr.json" "D:\Media\clip01.vi.json" "D:\Media\clip01.mp4" "clip01-localized"
rem END OF JOB LIST. Usually nothing below needs to be changed.
rem ================================================================

goto :summary

:build
set /a JOB_COUNT+=1
set "OCR_JSON=%~1"
set "TRANSLATION_JSON=%~2"
set "TARGET_VIDEO=%~3"
set "PROJECT_NAME=%~4"
echo.
echo [CAPCUT BATCH] Job %JOB_COUNT%: %PROJECT_NAME%
if /i "%PROJECT_PYTHON%"=="python" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [CAPCUT BATCH] ERROR: Python was not found. Set OPENREEL_PROJECT_PYTHON to python.exe.
    set /a FAILED_COUNT+=1
    exit /b 0
  )
) else if not exist "%PROJECT_PYTHON%" (
  echo [CAPCUT BATCH] ERROR: Python not found: %PROJECT_PYTHON%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if not exist "%PROJECT_BUILDER%" (
  echo [CAPCUT BATCH] ERROR: builder not found: %PROJECT_BUILDER%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if not exist "%TEMPLATE_PROJECT%\draft_content.json" (
  echo [CAPCUT BATCH] ERROR: invalid template project: %TEMPLATE_PROJECT%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if not exist "%OCR_JSON%" (
  echo [CAPCUT BATCH] ERROR: OCR JSON not found: %OCR_JSON%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if not exist "%TRANSLATION_JSON%" (
  echo [CAPCUT BATCH] ERROR: translation JSON not found: %TRANSLATION_JSON%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if not exist "%TARGET_VIDEO%" (
  echo [CAPCUT BATCH] ERROR: video not found: %TARGET_VIDEO%
  set /a FAILED_COUNT+=1
  exit /b 0
)
if exist "%CAPCUT_PROJECT_ROOT%\%PROJECT_NAME%" (
  echo [CAPCUT BATCH] ERROR: project already exists; it will not be overwritten.
  set /a FAILED_COUNT+=1
  exit /b 0
)
"%PROJECT_PYTHON%" "%PROJECT_BUILDER%" "%OCR_JSON%" "%TRANSLATION_JSON%" --video "%TARGET_VIDEO%" --template-project "%TEMPLATE_PROJECT%" --capcut-project-root "%CAPCUT_PROJECT_ROOT%" --project-name "%PROJECT_NAME%" --background-cover-mode "%BACKGROUND_COVER_MODE%"
if errorlevel 1 (
  echo [CAPCUT BATCH] FAILED: %PROJECT_NAME%
  set /a FAILED_COUNT+=1
) else (
  echo [CAPCUT BATCH] OK: %CAPCUT_PROJECT_ROOT%\%PROJECT_NAME%
  set /a SUCCESS_COUNT+=1
)
exit /b 0

:summary
echo.
echo [CAPCUT BATCH] Complete: total=%JOB_COUNT% success=%SUCCESS_COUNT% failed=%FAILED_COUNT%
if %JOB_COUNT% EQU 0 (
  echo [CAPCUT BATCH] No enabled jobs. Remove "rem " from a sample line or add call :build lines.
  exit /b 2
)
if %FAILED_COUNT% GTR 0 exit /b 1
exit /b 0
