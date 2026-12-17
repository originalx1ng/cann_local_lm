# Examples: .\run.ps1 verify ; .\run.ps1 run --model qwen3.5
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$python = Join-Path (Split-Path $repo -Parent) '.venv/Scripts/python.exe'
if ($env:AIPC_PYTHON) { $python = $env:AIPC_PYTHON }
if (!(Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
Push-Location -LiteralPath $repo
try {
    & $python -X utf8 (Join-Path $PSScriptRoot 'cli.py') @args
    if ($LASTEXITCODE) { throw "AIPC benchmark failed (exit $LASTEXITCODE). See retained output evidence." }
} finally {
    Pop-Location
}
