$ErrorActionPreference = "Stop"
$Target = Join-Path $env:APPDATA "Microsoft\Windows\SendTo\ModelChat Import.cmd"
if (Test-Path -LiteralPath $Target) {
    Remove-Item -LiteralPath $Target -Force
    Write-Host "Removed: $Target"
} else {
    Write-Host "ModelChat Send To integration is not installed."
}
