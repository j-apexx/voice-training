param(
    [string]$SourceDirectory,
    [string]$DestinationDirectory,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repositoryRoot = Split-Path -Parent $PSScriptRoot
if (-not $SourceDirectory) {
    $SourceDirectory = Join-Path $repositoryRoot "training\output\voice"
}
if (-not $DestinationDirectory) {
    $DestinationDirectory = Join-Path $PSScriptRoot "model-files"
}

$sourcePath = [System.IO.Path]::GetFullPath($SourceDirectory)
$destinationPath = [System.IO.Path]::GetFullPath($DestinationDirectory)
if ([string]::Equals(
        $sourcePath.TrimEnd('\', '/'),
        $destinationPath.TrimEnd('\', '/'),
        [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Source and destination must be different folders."
}

$modelFiles = @("voice.pth", "voice.index")
foreach ($file in $modelFiles) {
    $path = Join-Path $sourcePath $file
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required model file is missing: $path. Wait for training/export to finish, or pass -SourceDirectory."
    }
    if ((Get-Item -LiteralPath $path).Length -eq 0) {
        throw "Model file is empty: $path"
    }
}

if ((Test-Path -LiteralPath $destinationPath) -and -not $Force) {
    if (Get-ChildItem -LiteralPath $destinationPath -Force | Select-Object -First 1) {
        throw "Destination is not empty: $destinationPath. Choose another destination or pass -Force to replace the model files."
    }
}

New-Item -ItemType Directory -Path $destinationPath -Force | Out-Null
foreach ($file in $modelFiles) {
    Copy-Item -LiteralPath (Join-Path $sourcePath $file) `
        -Destination (Join-Path $destinationPath $file) -Force:$Force
}

Write-Host "Model files staged in $destinationPath"
Get-FileHash -Algorithm SHA256 -LiteralPath (
    $modelFiles | ForEach-Object { Join-Path $destinationPath $_ }
) |
    Format-Table -AutoSize
