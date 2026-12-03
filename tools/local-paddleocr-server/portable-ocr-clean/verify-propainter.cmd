@echo off
setlocal
cd /d "%~dp0"
set "PROPAINTER_ROOT=%CD%\third-party\ProPainter"
set "PROPAINTER_PYTHON=%PROPAINTER_ROOT%\.venv\Scripts\python.exe"
if not exist "%PROPAINTER_PYTHON%" (
  echo [ERROR] ProPainter environment was not found.
  exit /b 2
)
"%PROPAINTER_PYTHON%" verify_portable_environment.py --mode propainter --propainter-root "%PROPAINTER_ROOT%"
exit /b %ERRORLEVEL%
