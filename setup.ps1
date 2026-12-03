param(
    [ValidateSet('control','ocr-cpu','ocr-gpu','propainter')]
    [string]$Component = 'control',
    [string]$Python = 'python',
    [string]$CudaPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8'
)
$ErrorActionPreference = 'Stop'
function Invoke-Checked([string]$exe, [string[]]$arguments) {
    $ErrorActionPreference = 'Continue'
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $exe $arguments" }
}
Invoke-Checked $Python @('-c', 'import sys,struct; assert sys.version_info[:2] == (3,10) and struct.calcsize(''P'')==8, ''Use Python 3.10 x64''')
foreach ($tool in @('ffmpeg','ffprobe')) {
    if (!(Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool must be on PATH" }
}
$name = if ($Component -like 'ocr-*') { 'ocr' } else { $Component }
$exe = Join-Path $PSScriptRoot ".venvs\$name\Scripts\python.exe"
if ($Component -eq 'ocr-gpu') {
    foreach ($dll in @('cudnn64_8.dll','cudnn_ops_infer64_8.dll','zlibwapi.dll')) {
        if (!(Test-Path -LiteralPath "$CudaPath\bin\$dll")) { throw "Missing $CudaPath\bin\$dll; see INSTALL.md" }
    }
}
if (!(Test-Path -LiteralPath $exe)) {
    Invoke-Checked $Python @('-m','venv',(Join-Path $PSScriptRoot ".venvs\$name"))
}
Invoke-Checked $exe @('-m','pip','install','--upgrade','pip')
if ($Component -eq 'propainter') {
    $repo = Join-Path $PSScriptRoot 'third-party\ProPainter'
    $revision = 'e870e79321c31b733e2031af5aa2fb1fe3ac7eec'
    if (!(Test-Path -LiteralPath $repo)) {
        Invoke-Checked 'git' @('clone','https://github.com/sczhou/ProPainter.git',$repo)
        Invoke-Checked 'git' @('-C',$repo,'checkout','--detach',$revision)
    } else {
        $head = & git -C $repo rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $head.Trim() -ne $revision) { throw 'Existing ProPainter differs from pinned revision; use a separate checkout, no overwrite.' }
    }
    Invoke-Checked $exe @('-m','pip','install','torch==2.1.2','torchvision==0.16.2','--index-url','https://download.pytorch.org/whl/cu118')
    Invoke-Checked $exe @('-m','pip','install','-r',"$repo\requirements.txt")
    Invoke-Checked $exe @('-m','pip','install','numpy==1.26.4','opencv-python==4.10.0.84')
} else {
    Invoke-Checked $exe @('-m','pip','install','-r',"$PSScriptRoot\requirements-runtime.txt")
    if ($Component -like 'ocr-*') {
        Invoke-Checked $exe @('-m','pip','install','-r',"$PSScriptRoot\tools\local-paddleocr-server\requirements-kf8.txt")
        # Only this newly managed OCR environment is modified, never a model venv.
        Invoke-Checked $exe @('-m','pip','uninstall','-y','paddlepaddle','paddlepaddle-gpu')
        if ($Component -eq 'ocr-gpu') {
            Invoke-Checked $exe @('-m','pip','install','paddlepaddle-gpu==2.6.1','--index-url','https://www.paddlepaddle.org.cn/packages/stable/cu118/','--extra-index-url','https://pypi.org/simple')
        } else {
            Invoke-Checked $exe @('-m','pip','install','paddlepaddle==2.6.2')
        }
    }
}
Invoke-Checked $exe @('-m','pip','check')
Write-Host "[setup] Ready: $exe. Models download on first use; not included in Git."
