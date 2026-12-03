@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python Launcher was not found. Install Python 3.10 x64 first.
  echo See README_VI.md.
  exit /b 2
)

py -3.10 -c "import struct; raise SystemExit(0 if struct.calcsize('P') * 8 == 64 else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 x64 was not found.
  exit /b 2
)

if not exist ".venv\Scripts\python.exe" (
  echo [SETUP] Creating .venv with Python 3.10...
  py -3.10 -m venv .venv
  if errorlevel 1 exit /b 2
)

set "PYTHON=%CD%\.venv\Scripts\python.exe"
echo [SETUP] Updating pip...
"%PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 2

echo [SETUP] Installing Step 1 dependencies...
"%PYTHON%" -m pip install -r requirements-step1.txt
if errorlevel 1 exit /b 2

"%PYTHON%" -m pip uninstall -y paddlepaddle-gpu >nul 2>&1
echo [SETUP] Installing PaddlePaddle CPU 2.6.2...
"%PYTHON%" -m pip install paddlepaddle==2.6.2
if errorlevel 1 exit /b 2

call verify-environment.cmd
exit /b %ERRORLEVEL%
