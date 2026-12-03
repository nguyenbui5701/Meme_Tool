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

if not defined CUDA_PATH if defined CUDA_PATH_V11_8 set "CUDA_PATH=%CUDA_PATH_V11_8%"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"

if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo [ERROR] CUDA Toolkit 11.8 was not found at:
  echo %CUDA_PATH%
  echo Install CUDA 11.8 or set CUDA_PATH before running this file.
  exit /b 2
)
if not exist "%CUDA_PATH%\bin\cudnn_ops_infer64_8.dll" (
  echo [ERROR] cuDNN 8 DLL was not found in %CUDA_PATH%\bin
  echo Install cuDNN 8.6 for CUDA 11.x. See README_VI.md.
  exit /b 2
)
if not exist "%CUDA_PATH%\bin\zlibwapi.dll" (
  echo [ERROR] zlibwapi.dll was not found in %CUDA_PATH%\bin
  echo Install the cuDNN Windows zlib dependency. See README_VI.md.
  exit /b 2
)

set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib\x64;%PATH%"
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

"%PYTHON%" -m pip uninstall -y paddlepaddle paddlepaddle-gpu >nul 2>&1
echo [SETUP] Installing PaddlePaddle GPU 2.6.1 for CUDA 11.8...
"%PYTHON%" -m pip install paddlepaddle-gpu==2.6.1 --index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/ --extra-index-url https://pypi.org/simple
if errorlevel 1 exit /b 2

call verify-environment.cmd
exit /b %ERRORLEVEL%
