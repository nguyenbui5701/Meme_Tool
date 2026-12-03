@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python Launcher was not found. Install Python 3.10 x64 first.
  exit /b 2
)
py -3.10 -c "import struct; raise SystemExit(0 if struct.calcsize('P') * 8 == 64 else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 x64 was not found.
  exit /b 2
)
if not exist ".venv-ocr\Scripts\python.exe" (
  echo [SETUP OCR] Creating .venv-ocr...
  py -3.10 -m venv .venv-ocr
  if errorlevel 1 exit /b 2
)
set "OCR_PYTHON=%CD%\.venv-ocr\Scripts\python.exe"
"%OCR_PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 2
"%OCR_PYTHON%" -m pip install -r requirements-ocr.txt
if errorlevel 1 exit /b 2
"%OCR_PYTHON%" -m pip uninstall -y paddlepaddle paddlepaddle-gpu >nul 2>&1
"%OCR_PYTHON%" -m pip install paddlepaddle==2.6.2
if errorlevel 1 exit /b 2

call verify-ocr.cmd
exit /b %ERRORLEVEL%
