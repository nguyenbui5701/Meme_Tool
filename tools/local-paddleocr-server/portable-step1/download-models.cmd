@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found. Run a setup script first.
  exit /b 2
)

".venv\Scripts\python.exe" verify_environment.py --prepare-models
exit /b %ERRORLEVEL%
