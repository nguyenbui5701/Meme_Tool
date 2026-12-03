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

if not defined CUDA_PATH if defined CUDA_PATH_V11_8 set "CUDA_PATH=%CUDA_PATH_V11_8%"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if not exist "%CUDA_PATH%\bin\cudnn64_8.dll" (
  echo [ERROR] cudnn64_8.dll was not found in %CUDA_PATH%\bin
  echo Install CUDA 11.8, cuDNN 8 and zlibwapi.dll as described in README_VI.md.
  exit /b 2
)
if not exist "%CUDA_PATH%\bin\cudnn_ops_infer64_8.dll" (
  echo [ERROR] cuDNN 8 was not found in %CUDA_PATH%\bin
  echo Install CUDA 11.8, cuDNN 8 and zlibwapi.dll as described in README_VI.md.
  exit /b 2
)
if not exist "%CUDA_PATH%\bin\zlibwapi.dll" (
  echo [ERROR] zlibwapi.dll was not found in %CUDA_PATH%\bin
  exit /b 2
)
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib\x64;%PATH%"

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
"%OCR_PYTHON%" -m pip install paddlepaddle-gpu==2.6.1 --index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/ --extra-index-url https://pypi.org/simple
if errorlevel 1 exit /b 2

call verify-ocr.cmd
exit /b %ERRORLEVEL%
