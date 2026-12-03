@echo off
setlocal
call "%~dp0run-video-ocr-kf8.cmd" %*
exit /b %ERRORLEVEL%
