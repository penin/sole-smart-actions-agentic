# One-time setup of the speech recognition service (faster-whisper) in its OWN virtual environment (.venv-asr).
# The main application never needs these packages.
#   powershell -ExecutionPolicy Bypass -File scripts\asr\setup_asr_service.ps1 [-Python "py -3.13"]
param([string]$Python = "py -3.13")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
if (-not (Test-Path ".venv-asr\Scripts\python.exe")) {
  Write-Host "Creating .venv-asr with $Python"
  Invoke-Expression "$Python -m venv .venv-asr"
}
& .venv-asr\Scripts\python.exe -m pip install --upgrade pip
& .venv-asr\Scripts\python.exe -m pip install -r asr_service\requirements.txt
& .venv-asr\Scripts\python.exe -c "from asr_service.engine import add_nvidia_dll_dirs; add_nvidia_dll_dirs(); import ctranslate2, faster_whisper; print('faster-whisper', faster_whisper.__version__, '| ctranslate2', ctranslate2.__version__, '| CUDA devices:', ctranslate2.get_cuda_device_count())"
Write-Host "Done. Start the service with scripts\asr\start_asr_service.ps1 (the model downloads on first start, ~1.6 GB)."
