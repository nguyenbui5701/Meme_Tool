@echo off
setlocal
cd /d "%~dp0"

set "MAIN_PYTHON=%CD%\.venv-ocr\Scripts\python.exe"
set "PROPAINTER_ROOT=%CD%\third-party\ProPainter"
set "PROPAINTER_PYTHON=%PROPAINTER_ROOT%\.venv\Scripts\python.exe"
if not exist "%MAIN_PYTHON%" (
  echo [ERROR] OCR/main environment was not found. Run setup-ocr-gpu-cu118.cmd first.
  exit /b 2
)
if not exist "%PROPAINTER_PYTHON%" (
  echo [ERROR] ProPainter environment was not found. Run setup-propainter-cu118.cmd first.
  exit /b 2
)
if not exist "%PROPAINTER_ROOT%\inference_propainter.py" (
  echo [ERROR] ProPainter source was not found: %PROPAINTER_ROOT%
  exit /b 2
)
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo [ERROR] FFmpeg was not found on PATH. Install it as described in README_VI.md.
  exit /b 2
)
where ffprobe >nul 2>&1
if errorlevel 1 (
  echo [ERROR] ffprobe was not found on PATH.
  exit /b 2
)
if "%~2"=="" (
  echo Usage: run-video-clean.cmd "D:\video\input.mp4" "D:\video\input.json" --output "D:\video\input.clean.mp4" --inpaint-assets-zip "D:\video\input.inpaint-assets.zip"
  exit /b 2
)
set "PYTHONUTF8=1"

echo [VIDEO CLEAN] Main Python: %MAIN_PYTHON%
echo [VIDEO CLEAN] ProPainter: %PROPAINTER_ROOT%
echo [VIDEO CLEAN] ProPainter Python: %PROPAINTER_PYTHON%
"%MAIN_PYTHON%" "%CD%\remove_chinese_text.py" --propainter-root "%PROPAINTER_ROOT%" --propainter-python "%PROPAINTER_PYTHON%" --fallback-engine opencv %*
exit /b %ERRORLEVEL%
