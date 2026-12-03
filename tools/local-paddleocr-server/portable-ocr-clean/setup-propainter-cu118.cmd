@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python Launcher was not found. Install Python 3.10 x64 first.
  exit /b 2
)
where git >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Git was not found. Install Git for Windows first.
  exit /b 2
)
py -3.10 -c "import struct; raise SystemExit(0 if struct.calcsize('P') * 8 == 64 else 1)"
if errorlevel 1 (
  echo [ERROR] Python 3.10 x64 was not found.
  exit /b 2
)

set "PROPAINTER_ROOT=%CD%\third-party\ProPainter"
if not exist "%PROPAINTER_ROOT%\inference_propainter.py" (
  echo [SETUP PROPAINTER] Downloading official source...
  if not exist "%CD%\third-party" mkdir "%CD%\third-party"
  git clone https://github.com/sczhou/ProPainter.git "%PROPAINTER_ROOT%"
  if errorlevel 1 exit /b 2
)

rem Pin the official source revision used to validate this OpenReel worker.
git -C "%PROPAINTER_ROOT%" fetch --depth 1 origin e870e79321c31b733e2031af5aa2fb1fe3ac7eec
if errorlevel 1 exit /b 2
git -C "%PROPAINTER_ROOT%" checkout --detach e870e79321c31b733e2031af5aa2fb1fe3ac7eec
if errorlevel 1 exit /b 2

if not exist "%PROPAINTER_ROOT%\.venv\Scripts\python.exe" (
  echo [SETUP PROPAINTER] Creating separate environment...
  py -3.10 -m venv "%PROPAINTER_ROOT%\.venv"
  if errorlevel 1 exit /b 2
)
set "PROPAINTER_PYTHON=%PROPAINTER_ROOT%\.venv\Scripts\python.exe"
"%PROPAINTER_PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 2
"%PROPAINTER_PYTHON%" -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 exit /b 2
"%PROPAINTER_PYTHON%" -m pip install -r "%PROPAINTER_ROOT%\requirements.txt"
if errorlevel 1 exit /b 2
"%PROPAINTER_PYTHON%" -m pip install --force-reinstall numpy==1.26.4 opencv-python==4.10.0.84
if errorlevel 1 exit /b 2

call verify-propainter.cmd
exit /b %ERRORLEVEL%
