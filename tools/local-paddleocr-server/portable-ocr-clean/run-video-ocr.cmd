@echo off
setlocal
cd /d "%~dp0"

set "OCR_PYTHON=%CD%\.venv-ocr\Scripts\python.exe"
if not exist "%OCR_PYTHON%" (
  echo [ERROR] OCR environment was not found. Run setup-ocr-gpu-cu118.cmd first.
  exit /b 2
)
if "%~1"=="" (
  echo Usage: run-video-ocr.cmd "D:\video\input.mp4" --output "D:\video\input.json" --inpaint-assets-zip "D:\video\input.inpaint-assets.zip" --tracking-mode keyframes --sample-step-frames 1
  exit /b 2
)
if not defined CUDA_PATH if defined CUDA_PATH_V11_8 set "CUDA_PATH=%CUDA_PATH_V11_8%"
if not defined CUDA_PATH if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib\x64;%PATH%"
set "PYTHONUTF8=1"

echo [OCR] Python: %OCR_PYTHON%
"%OCR_PYTHON%" "%CD%\video_ocr_timeline_v4_smooth_fix3_no_flicker.py" %*
exit /b %ERRORLEVEL%
