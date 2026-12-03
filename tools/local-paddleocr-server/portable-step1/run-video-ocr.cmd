@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%CD%\.venv\Scripts\python.exe"
set "OCR_SCRIPT=%CD%\video_ocr_timeline_v4_smooth_fix3_no_flicker.py"

if not exist "%PYTHON%" (
  echo [ERROR] .venv was not found. Run setup-gpu-cu118.cmd or setup-cpu.cmd first.
  exit /b 2
)
if not exist "%OCR_SCRIPT%" (
  echo [ERROR] OCR script was not found: %OCR_SCRIPT%
  exit /b 2
)
if "%~1"=="" (
  echo Usage:
  echo   run-video-ocr.cmd "D:\path\input.mp4" --output "D:\path\output.json" --inpaint-assets-zip "D:\path\assets.zip" --tracking-mode keyframes --sample-step-frames 1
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

echo [OCR] Python: %PYTHON%
if defined CUDA_PATH echo [OCR] CUDA: %CUDA_PATH%
if defined MODEL_ARGS echo [OCR] Using bundled Chinese OCR models.

"%PYTHON%" "%OCR_SCRIPT%" %MODEL_ARGS% %*
exit /b %ERRORLEVEL%
