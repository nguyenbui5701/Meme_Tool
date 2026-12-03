[CmdletBinding()]
param(
    [string]$OutputDirectory
)

$ErrorActionPreference = "Stop"
$bundleName = "openreel-ocr-propainter-windows"
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = $PSScriptRoot
}
$outputRoot = [System.IO.Path]::GetFullPath($OutputDirectory)
$stagingRoot = [System.IO.Path]::GetFullPath((Join-Path $outputRoot ".portable-package-staging"))
$stagingPath = [System.IO.Path]::GetFullPath((Join-Path $stagingRoot $bundleName))
$zipPath = [System.IO.Path]::GetFullPath((Join-Path $outputRoot "$bundleName.zip"))
$checksumPath = "$zipPath.sha256"
$expectedPrefix = $stagingRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

if (-not $stagingPath.StartsWith($expectedPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to stage outside the package staging directory: $stagingPath"
}

New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
if (Test-Path -LiteralPath $stagingRoot) {
    Remove-Item -LiteralPath $stagingRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stagingPath | Out-Null

$templateRoot = Join-Path $PSScriptRoot "portable-ocr-clean"
$templateFiles = @(
    "README_VI.md",
    "requirements-ocr.txt",
    "setup-ocr-gpu-cu118.cmd",
    "setup-ocr-cpu.cmd",
    "setup-propainter-cu118.cmd",
    "run-video-ocr.cmd",
    "run-video-clean.cmd",
    "verify-ocr.cmd",
    "verify-propainter.cmd",
    "download-ocr-models.cmd",
    "verify_portable_environment.py"
)
$sourceFiles = @(
    "video_ocr_timeline_v4_smooth_fix3_no_flicker.py",
    "remove_chinese_text.py",
    "propainter_worker.py",
    "inpaint_lama_worker.py"
)
foreach ($name in $templateFiles) {
    Copy-Item -LiteralPath (Join-Path $templateRoot $name) -Destination $stagingPath
}
foreach ($name in $sourceFiles) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $stagingPath
}

$hashes = [ordered]@{}
foreach ($name in $sourceFiles) {
    $hashes[$name] = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $stagingPath $name)).Hash
}
$manifest = [ordered]@{
    bundle = $bundleName
    generatedAt = (Get-Date).ToString("o")
    platform = "Windows x64"
    python = "3.10 x64"
    paddleGpu = "2.6.1 (CUDA 11.8)"
    paddleOcr = "2.9.1"
    pytorch = "2.1.2+cu118"
    torchvision = "0.16.2+cu118"
    proPainterRevision = "e870e79321c31b733e2031af5aa2fb1fe3ac7eec"
    includesLibraries = $false
    includesPythonEnvironments = $false
    includesModelsOrWeights = $false
    sourceSha256 = $hashes
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $stagingPath "PACKAGE-MANIFEST.json") -Encoding UTF8

if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}
Compress-Archive -LiteralPath $stagingPath -DestinationPath $zipPath -CompressionLevel Optimal
$zipHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash
"$zipHash  $([System.IO.Path]::GetFileName($zipPath))" | Set-Content -LiteralPath $checksumPath -Encoding ASCII
$zip = Get-Item -LiteralPath $zipPath

Remove-Item -LiteralPath $stagingRoot -Recurse -Force
Write-Host "[portable] ZIP: $zipPath"
Write-Host "[portable] SHA256: $zipHash"
Write-Host ("[portable] Size: {0:N2} MB" -f ($zip.Length / 1MB))
Write-Host "[portable] Libraries/models/venv included: no"
