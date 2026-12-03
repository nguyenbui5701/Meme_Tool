@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"

set "VERIFY_PYTHON="
if defined OPENREEL_OCR_PYTHON set "VERIFY_PYTHON=%OPENREEL_OCR_PYTHON%"
if not defined VERIFY_PYTHON if exist "%CD%\.venv\Scripts\python.exe" set "VERIFY_PYTHON=%CD%\.venv\Scripts\python.exe"
if not defined VERIFY_PYTHON if exist "%CD%\..\..\..\..\.venv-libretranslate\Scripts\python.exe" set "VERIFY_PYTHON=%CD%\..\..\..\..\.venv-libretranslate\Scripts\python.exe"
if not defined VERIFY_PYTHON set "VERIFY_PYTHON=python"

if /i "%VERIFY_PYTHON%"=="python" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [KF8 VERIFY] ERROR: Python was not found. Set OPENREEL_OCR_PYTHON first.
    exit /b 2
  )
) else if not exist "%VERIFY_PYTHON%" (
  echo [KF8 VERIFY] ERROR: Python not found: %VERIFY_PYTHON%
  exit /b 2
)

"%VERIFY_PYTHON%" "%CD%\verify_kf8_update.py"
exit /b %ERRORLEVEL%
