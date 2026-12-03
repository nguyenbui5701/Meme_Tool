@echo off
setlocal
cd /d "%~dp0"
if not defined CUDA_PATH if defined CUDA_PATH_V11_8 set "CUDA_PATH=%CUDA_PATH_V11_8%"
if not defined CUDA_PATH if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib\x64;%PATH%"
if not exist ".venv-ocr\Scripts\python.exe" (
  echo [ERROR] .venv-ocr was not found.
  exit /b 2
)
".venv-ocr\Scripts\python.exe" verify_portable_environment.py --mode ocr --prepare-models
exit /b %ERRORLEVEL%
