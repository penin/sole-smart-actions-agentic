# Start the speech recognition service (keeps running in this window; Ctrl+C to stop).
# Reads the ASR_* settings from the repository's .env. Listens on 127.0.0.1 only.
#   powershell -ExecutionPolicy Bypass -File scripts\asr\start_asr_service.ps1 [-Port 8001]
param([int]$Port = 8001)
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
if (-not (Test-Path ".venv-asr\Scripts\python.exe")) { throw "Run scripts\asr\setup_asr_service.ps1 first." }
if (Test-Path ".env") {
  foreach ($line in Get-Content ".env") {
    if ($line -match '^\s*(ASR_[A-Z_]+)\s*=\s*([^#]*)') { Set-Item -Path ("Env:" + $Matches[1]) -Value $Matches[2].Trim() }
  }
}
$env:ASR_SERVICE_AUTOCREATE = "1"
Write-Host "ASR service: model $($env:ASR_MODEL) on http://127.0.0.1:$Port"
& .venv-asr\Scripts\python.exe -m uvicorn asr_service.app:app --host 127.0.0.1 --port $Port --workers 1
