$ErrorActionPreference = "Stop"
$Target = Join-Path $env:APPDATA "Microsoft\Windows\SendTo\DocuNest Import.cmd"
if (Test-Path -LiteralPath $Target) {
    Remove-Item -LiteralPath $Target -Force
    Write-Host "Removed: $Target"
} else {
    Write-Host "DocuNest Send To integration is not installed."
}
