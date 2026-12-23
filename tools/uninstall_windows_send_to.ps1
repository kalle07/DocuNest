$ErrorActionPreference = "Stop"
$Target = Join-Path $env:APPDATA "Microsoft\Windows\SendTo\DocuVela Import.cmd"
if (Test-Path -LiteralPath $Target) {
    Remove-Item -LiteralPath $Target -Force
    Write-Host "Removed: $Target"
} else {
    Write-Host "DocuVela Send To integration is not installed."
}
