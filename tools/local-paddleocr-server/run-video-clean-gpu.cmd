@echo off
setlocal
if not defined OPENREEL_PYTHON set "OPENREEL_PYTHON=%~dp0..\..\.venvs\control\Scripts\python.exe"
if not defined PROPAINTER_ROOT set "PROPAINTER_ROOT=%~dp0..\..\third-party\ProPainter"
if not defined PROPAINTER_PYTHON set "PROPAINTER_PYTHON=%~dp0..\..\.venvs\propainter\Scripts\python.exe"
set "PYTHONUTF8=1"
"%OPENREEL_PYTHON%" "%~dp0remove_chinese_text.py" %*
exit /b %ERRORLEVEL%
