@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"

set "OCR_PYTHON=%~dp0..\..\.venvs\ocr\Scripts\python.exe"
if defined OPENREEL_OCR_PYTHON set "OCR_PYTHON=%OPENREEL_OCR_PYTHON%"
if not defined OCR_PYTHON if exist "%CD%\.venv\Scripts\python.exe" set "OCR_PYTHON=%CD%\.venv\Scripts\python.exe"
if not defined OCR_PYTHON if exist "%CD%\..\..\..\..\.venv-libretranslate\Scripts\python.exe" set "OCR_PYTHON=%CD%\..\..\..\..\.venv-libretranslate\Scripts\python.exe"
if not defined OCR_PYTHON set "OCR_PYTHON=python"
set "OCR_SCRIPT=%CD%\video_ocr_timeline_v4_smooth_fix3_no_flicker.py"

if /i "%OCR_PYTHON%"=="python" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [KF8 OCR] ERROR: Python was not found.
    echo Set OPENREEL_OCR_PYTHON to the python.exe of the existing PaddleOCR environment.
    exit /b 2
  )
) else if not exist "%OCR_PYTHON%" (
  echo [KF8 OCR] ERROR: Python not found: %OCR_PYTHON%
  exit /b 2
)
if not exist "%OCR_SCRIPT%" (
  echo [KF8 OCR] ERROR: OCR script not found: %OCR_SCRIPT%
  exit /b 2
)
if "%~1"=="" (
  echo Usage: run-video-ocr-kf8.cmd "D:\path\input.mp4" --output "D:\path\output.json" [OCR options]
  exit /b 2
)

if not defined CUDA_PATH if defined CUDA_PATH_V11_8 set "CUDA_PATH=%CUDA_PATH_V11_8%"
if not defined CUDA_PATH if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib\x64;%PATH%"
set "PYTHONUTF8=1"

set "MODEL_ARGS="
if exist "%CD%\models\det\ch\ch_PP-OCRv4_det_infer\inference.pdmodel" set MODEL_ARGS=%MODEL_ARGS% --det-model-dir "%CD%\models\det\ch\ch_PP-OCRv4_det_infer"
if exist "%CD%\models\rec\ch\ch_PP-OCRv4_rec_infer\inference.pdmodel" set MODEL_ARGS=%MODEL_ARGS% --rec-model-dir "%CD%\models\rec\ch\ch_PP-OCRv4_rec_infer"
if exist "%CD%\models\cls\ch_ppocr_mobile_v2.0_cls_infer\inference.pdmodel" set MODEL_ARGS=%MODEL_ARGS% --cls-model-dir "%CD%\models\cls\ch_ppocr_mobile_v2.0_cls_infer"

echo [KF8 OCR] Python: %OCR_PYTHON%
echo [KF8 OCR] Script: %OCR_SCRIPT%
if defined CUDA_PATH echo [KF8 OCR] CUDA: %CUDA_PATH%
if defined MODEL_ARGS echo [KF8 OCR] Using bundled OCR models.

"%OCR_PYTHON%" "%OCR_SCRIPT%" %MODEL_ARGS% %*
exit /b %ERRORLEVEL%
