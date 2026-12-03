[CmdletBinding()]
param([string]$OutputDirectory)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = $PSScriptRoot
}
$bundleName = "openreel-kf8-update-windows"
$outputRoot = [System.IO.Path]::GetFullPath($OutputDirectory)
$stagingRoot = [System.IO.Path]::GetFullPath((Join-Path $outputRoot ".kf8-update-staging"))
$stagingPath = Join-Path $stagingRoot $bundleName
$zipPath = Join-Path $outputRoot "$bundleName.zip"
$checksumPath = "$zipPath.sha256"
$files = @(
    "video_ocr_timeline_v4_smooth_fix3_no_flicker.py",
    "run-video-ocr-kf8.cmd",
    "run_ocr_batch_kf8.cmd",
    "verify_kf8_update.py",
    "verify-kf8-update.cmd",
    "install-kf8-update.cmd",
    "build_capcut_project.py",
    "build_capcut_projects_batch.cmd",
    "localize_capcut_draft.py",
    "validate_capcut_keyframe_draft.py",
    "requirements-kf8.txt",
    "README_UPDATE_KF8_VI.md"
)

New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
if (Test-Path -LiteralPath $stagingRoot) {
    Remove-Item -LiteralPath $stagingRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stagingPath | Out-Null

$hashes = [ordered]@{}
foreach ($name in $files) {
    $source = Join-Path $PSScriptRoot $name
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Required KF8 package file not found: $source"
    }
    Copy-Item -LiteralPath $source -Destination (Join-Path $stagingPath $name)
    $hashes[$name] = (Get-FileHash -Algorithm SHA256 -LiteralPath $source).Hash
}

$manifest = [ordered]@{
    bundle = $bundleName
    generatedAt = (Get-Date).ToString("o")
    platform = "Windows x64"
    pipeline = "KF8"
    packageType = "code update only"
    includesPythonEnvironment = $false
    includesPaddleModels = $false
    includesCudaOrCudnn = $false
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

Write-Host "[KF8 PACKAGE] ZIP: $zipPath"
Write-Host "[KF8 PACKAGE] SHA256: $zipHash"
Write-Host ("[KF8 PACKAGE] Size: {0:N2} MB" -f ($zip.Length / 1MB))
Write-Host "[KF8 PACKAGE] Python/models/CUDA included: no"
