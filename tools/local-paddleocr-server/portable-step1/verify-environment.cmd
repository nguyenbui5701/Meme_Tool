@echo off
setlocal
cd /d "%~dp0"

if not defined CUDA_PATH if defined CUDA_PATH_V11_8 set "CUDA_PATH=%CUDA_PATH_V11_8%"
if not defined CUDA_PATH if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib\x64;%PATH%"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found. Run a setup script first.
  exit /b 2
)

".venv\Scripts\python.exe" verify_environment.py
exit /b %ERRORLEVEL%
