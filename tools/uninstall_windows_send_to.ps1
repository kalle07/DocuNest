$ErrorActionPreference = "Stop"
$Target = Join-Path $env:APPDATA "Microsoft\Windows\SendTo\InvenLens Import.cmd"
if (Test-Path -LiteralPath $Target) {
    Remove-Item -LiteralPath $Target -Force
    Write-Host "Removed: $Target"
} else {
    Write-Host "InvenLens Send To integration is not installed."
}
