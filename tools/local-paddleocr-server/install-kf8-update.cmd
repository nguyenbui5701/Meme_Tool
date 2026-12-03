@echo off
setlocal EnableExtensions DisableDelayedExpansion

if "%~1"=="" (
  echo Usage: install-kf8-update.cmd "D:\path\to\existing-ocr-tool-folder"
  echo The target must be the folder containing the old video OCR Python script.
  exit /b 2
)
set "TARGET=%~f1"
if not exist "%TARGET%" (
  echo [KF8 INSTALL] ERROR: target directory not found: %TARGET%
  exit /b 2
)
if not exist "%TARGET%\video_ocr_timeline_v4_smooth_fix3_no_flicker.py" (
  echo [KF8 INSTALL] ERROR: old canonical OCR script not found in: %TARGET%
  exit /b 2
)

set "BACKUP=%TARGET%\video_ocr_timeline_v4_smooth_fix3_no_flicker.pre-kf8.py"
if not exist "%BACKUP%" (
  copy /y "%TARGET%\video_ocr_timeline_v4_smooth_fix3_no_flicker.py" "%BACKUP%" >nul
  if errorlevel 1 (
    echo [KF8 INSTALL] ERROR: could not create backup: %BACKUP%
    exit /b 2
  )
  echo [KF8 INSTALL] Backup: %BACKUP%
)

for %%F in (
  video_ocr_timeline_v4_smooth_fix3_no_flicker.py
  run-video-ocr-kf8.cmd
  run_ocr_batch_kf8.cmd
  verify_kf8_update.py
  verify-kf8-update.cmd
  build_capcut_project.py
  build_capcut_projects_batch.cmd
  localize_capcut_draft.py
  validate_capcut_keyframe_draft.py
  requirements-kf8.txt
  README_UPDATE_KF8_VI.md
) do (
  if not exist "%~dp0%%F" (
    echo [KF8 INSTALL] ERROR: package file missing: %%F
    exit /b 2
  )
  copy /y "%~dp0%%F" "%TARGET%\%%F" >nul
  if errorlevel 1 (
    echo [KF8 INSTALL] ERROR: failed to copy %%F
    exit /b 2
  )
)

echo [KF8 INSTALL] Updated: %TARGET%
echo [KF8 INSTALL] Running verification...
call "%TARGET%\verify-kf8-update.cmd"
exit /b %ERRORLEVEL%
