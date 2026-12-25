param(
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$HelperScript = Join-Path $ProjectRoot "tools\invenlens_import.py"

if (-not $PythonExe) {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($PythonCommand) {
        $PythonExe = $PythonCommand.Source
    } else {
        $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            $ResolvedPython = & $PyLauncher.Source -3 -c "import sys; print(sys.executable)"
            if ($LASTEXITCODE -eq 0 -and $ResolvedPython) {
                $PythonExe = ($ResolvedPython | Select-Object -First 1).Trim()
            }
        }
        if (-not $PythonExe) {
            throw "Python 3 was not found. Pass the full python.exe path with -PythonExe."
        }
    }
}

if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Python executable not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $HelperScript -PathType Leaf)) {
    throw "InvenLens helper not found: $HelperScript"
}

$SendTo = Join-Path $env:APPDATA "Microsoft\Windows\SendTo"
New-Item -ItemType Directory -Force -Path $SendTo | Out-Null
$Target = Join-Path $SendTo "InvenLens Import.cmd"
$QuotedPython = '"' + $PythonExe.Replace('"', '""') + '"'
$QuotedHelper = '"' + $HelperScript.Replace('"', '""') + '"'
$Contents = @(
    "@echo off",
    "setlocal",
    "$QuotedPython $QuotedHelper -- %*",
    "if errorlevel 1 (",
    "  echo.",
    "  echo InvenLens import failed. See the message above.",
    "  pause",
    ")"
) -join "`r`n"
[System.IO.File]::WriteAllText($Target, $Contents + "`r`n", [System.Text.Encoding]::ASCII)
Write-Host "Installed: $Target"
Write-Host "Select PDF/TXT files or folders in Explorer, then right-click > Send to > InvenLens Import."
Write-Host "InvenLens must be running. Duplicate decisions are completed in its browser interface."
