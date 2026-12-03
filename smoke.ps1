param([string]$Python = "$PSScriptRoot\.venvs\control\Scripts\python.exe")
$ErrorActionPreference = 'Continue'
Push-Location "$PSScriptRoot\tools\local-paddleocr-server"
try {
    & $Python -B -X utf8 -c 'import cv2, numpy, PIL; import shutil; assert shutil.which(''ffmpeg'') and shutil.which(''ffprobe'')'
    if ($LASTEXITCODE -ne 0) { throw 'Missing runtime dependencies or FFmpeg.' }
    & $Python -B -X utf8 -m unittest discover -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed.' }
    foreach ($script in @('video_ocr_timeline_v4_smooth_fix3_no_flicker.py','translate_ocr_local.py','build_capcut_project.py','remove_chinese_text.py')) {
        & $Python -B -X utf8 $script --help
        if ($LASTEXITCODE -ne 0) { throw "CLI smoke failed: $script" }
    }
} finally { Pop-Location }
