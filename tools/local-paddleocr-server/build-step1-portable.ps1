[CmdletBinding()]
param(
    [string]$OutputDirectory,
    [string]$PaddleModelRoot,
    [switch]$WithoutModels
)

$ErrorActionPreference = "Stop"
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $PSScriptRoot "..\..\dist"
}
if (-not $PaddleModelRoot) {
    $PaddleModelRoot = Join-Path $env:USERPROFILE ".paddleocr\whl"
}
$bundleName = "openreel-step1-ocr-windows"
$outputRoot = [System.IO.Path]::GetFullPath($OutputDirectory)
$stagingPath = [System.IO.Path]::GetFullPath((Join-Path $outputRoot $bundleName))
$zipPath = [System.IO.Path]::GetFullPath((Join-Path $outputRoot "$bundleName.zip"))
$checksumPath = "$zipPath.sha256"
$expectedPrefix = $outputRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

if (-not $stagingPath.StartsWith($expectedPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to stage outside output directory: $stagingPath"
}

New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
if (Test-Path -LiteralPath $stagingPath) {
    Remove-Item -LiteralPath $stagingPath -Recurse -Force
}
New-Item -ItemType Directory -Path $stagingPath | Out-Null

$templateRoot = Join-Path $PSScriptRoot "portable-step1"
Copy-Item -LiteralPath (Join-Path $templateRoot "README_VI.md") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "requirements-step1.txt") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "setup-cpu.cmd") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "setup-gpu-cu118.cmd") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "run-video-ocr.cmd") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "verify-environment.cmd") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "download-models.cmd") -Destination $stagingPath
Copy-Item -LiteralPath (Join-Path $templateRoot "verify_environment.py") -Destination $stagingPath

$ocrScriptName = "video_ocr_timeline_v4_smooth_fix3_no_flicker.py"
$ocrScriptSource = Join-Path $PSScriptRoot $ocrScriptName
Copy-Item -LiteralPath $ocrScriptSource -Destination $stagingPath

$bundledModels = $false
if (-not $WithoutModels) {
    $modelMappings = @(
        @("det\ch\ch_PP-OCRv4_det_infer", "models\det\ch\ch_PP-OCRv4_det_infer"),
        @("rec\ch\ch_PP-OCRv4_rec_infer", "models\rec\ch\ch_PP-OCRv4_rec_infer"),
        @("cls\ch_ppocr_mobile_v2.0_cls_infer", "models\cls\ch_ppocr_mobile_v2.0_cls_infer")
    )
    foreach ($mapping in $modelMappings) {
        $source = Join-Path $PaddleModelRoot $mapping[0]
        if (-not (Test-Path -LiteralPath (Join-Path $source "inference.pdmodel"))) {
            throw "Required PaddleOCR model was not found: $source"
        }
        $destination = Join-Path $stagingPath $mapping[1]
        New-Item -ItemType Directory -Force -Path (Split-Path $destination -Parent) | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination -Recurse
    }
    $bundledModels = $true
}

$manifest = [ordered]@{
    bundle = $bundleName
    generatedAt = (Get-Date).ToString("o")
    platform = "Windows x64"
    python = "3.10"
    paddleCpu = "2.6.2"
    paddleGpu = "2.6.1 (CUDA 11.8, cuDNN 8)"
    paddleOcr = "2.9.1"
    bundledChineseModels = $bundledModels
    ocrScript = $ocrScriptName
    ocrScriptSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $ocrScriptSource).Hash
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $stagingPath "PACKAGE-MANIFEST.json") -Encoding UTF8

if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}
Compress-Archive -LiteralPath $stagingPath -DestinationPath $zipPath -CompressionLevel Optimal

$zip = Get-Item -LiteralPath $zipPath
$zipHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash
"$zipHash  $($zip.Name)" | Set-Content -LiteralPath $checksumPath -Encoding ASCII
Write-Host "[portable-step1] Folder: $stagingPath"
Write-Host "[portable-step1] ZIP: $zipPath"
Write-Host "[portable-step1] SHA256: $zipHash"
Write-Host ("[portable-step1] Size: {0:N1} MB" -f ($zip.Length / 1MB))
Write-Host "[portable-step1] Bundled Chinese models: $bundledModels"
