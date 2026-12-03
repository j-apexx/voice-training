param(
    [string]$SourceDirectory,
    [string]$DestinationDirectory,
    [string]$ModelRepository,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repositoryRoot = Split-Path -Parent $PSScriptRoot
if (-not $DestinationDirectory) {
    $DestinationDirectory = Join-Path $PSScriptRoot "model-files"
}

$destinationPath = [System.IO.Path]::GetFullPath($DestinationDirectory)

function Get-TrainingSetting([string]$Name) {
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ($value) {
        return $value
    }

    $envPath = Join-Path $repositoryRoot "training\.env"
    if (Test-Path -LiteralPath $envPath -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $envPath) {
            if ($line -match "^\s*$([regex]::Escape($Name))\s*=\s*(.*?)\s*$") {
                $value = $Matches[1].Trim()
                if ($value.Length -ge 2 -and
                    (($value[0] -eq '"' -and $value[$value.Length - 1] -eq '"') -or
                     ($value[0] -eq "'" -and $value[$value.Length - 1] -eq "'"))) {
                    $value = $value.Substring(1, $value.Length - 2)
                }
                return $value
            }
        }
    }
    return $null
}

$modelFiles = @("voice.pth", "voice.index")

if ($SourceDirectory) {
    $sourcePath = [System.IO.Path]::GetFullPath($SourceDirectory)
    if ([string]::Equals(
            $sourcePath.TrimEnd('\', '/'),
            $destinationPath.TrimEnd('\', '/'),
            [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Source and destination must be different folders."
    }
    foreach ($file in $modelFiles) {
        $path = Join-Path $sourcePath $file
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Required model file is missing: $path. Wait for training/export to finish, or pass -SourceDirectory."
        }
        if ((Get-Item -LiteralPath $path).Length -eq 0) {
            throw "Model file is empty: $path"
        }
    }
}
else {
    if (-not $ModelRepository) {
        $ModelRepository = Get-TrainingSetting "HF_MODEL_REPO"
    }
    if (-not $ModelRepository -or $ModelRepository -notmatch '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$') {
        throw "Set HF_MODEL_REPO in training\.env or the environment, or pass -ModelRepository owner/model."
    }
}

if ((Test-Path -LiteralPath $destinationPath) -and -not $Force) {
    if (Get-ChildItem -LiteralPath $destinationPath -Force | Select-Object -First 1) {
        throw "Destination is not empty: $destinationPath. Choose another destination or pass -Force to replace the model files."
    }
}

New-Item -ItemType Directory -Path $destinationPath -Force | Out-Null

if ($SourceDirectory) {
    foreach ($file in $modelFiles) {
        Copy-Item -LiteralPath (Join-Path $sourcePath $file) `
            -Destination (Join-Path $destinationPath $file) -Force:$Force
    }
}
else {
    $token = Get-TrainingSetting "HF_TOKEN"
    $headers = @{}
    if ($token) {
        $headers.Authorization = "Bearer $token"
    }

    $downloads = @()
    try {
        foreach ($file in $modelFiles) {
            $temporaryPath = Join-Path ([System.IO.Path]::GetTempPath()) (
                [guid]::NewGuid().ToString() + "-" + $file
            )
            $downloads += [pscustomobject]@{
                File = $file
                Path = $temporaryPath
            }
            $uri = "https://huggingface.co/$ModelRepository/resolve/main/$file" +
                "?download=true"
            try {
                Invoke-WebRequest -Uri $uri -Headers $headers -OutFile $temporaryPath `
                    -UseBasicParsing
            }
            catch {
                throw "Failed to download $file from Hugging Face repo '$ModelRepository': $($_.Exception.Message)"
            }
            if (-not (Test-Path -LiteralPath $temporaryPath -PathType Leaf) -or
                (Get-Item -LiteralPath $temporaryPath).Length -eq 0) {
                throw "Downloaded model file is missing or empty: $file"
            }
        }

        foreach ($download in $downloads) {
            Move-Item -LiteralPath $download.Path `
                -Destination (Join-Path $destinationPath $download.File) -Force
        }
    }
    finally {
        foreach ($download in $downloads) {
            if (Test-Path -LiteralPath $download.Path) {
                Remove-Item -LiteralPath $download.Path -Force
            }
        }
    }
}

Write-Host "Model files staged in $destinationPath"
Get-FileHash -Algorithm SHA256 -LiteralPath (
    $modelFiles | ForEach-Object { Join-Path $destinationPath $_ }
) |
    Format-Table -AutoSize
