$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    Write-Error "Project virtual-environment Python was not found: $Python"
    exit 1
}
& $Python (Join-Path $PSScriptRoot "run_forward_002_daily.py") @args
exit $LASTEXITCODE
