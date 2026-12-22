$ErrorActionPreference = "Stop"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "FFmpeg missing. Run: winget install Gyan.FFmpeg  then open a new terminal." ; exit 1
}
py -3.12 -m venv venv
if ($LASTEXITCODE) { Write-Host "Install Python 3.12: winget install Python.Python.3.12" ; exit 1 }
.\venv\Scripts\python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\venv\Scripts\python -m pytest -q tests
