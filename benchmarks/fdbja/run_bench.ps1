<#
.SYNOPSIS
    Run Full-Duplex-Bench-JA (fdbja) against a running DuplexKit server.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\benchmarks\fdbja\run_bench.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\benchmarks\fdbja\run_bench.ps1 -Overwrite
#>
param(
    [string]$Config = "benchmarks/fdbja/config.yaml",
    [int]$Limit = 0,
    [switch]$Overwrite = $false
)

$ErrorActionPreference = "Stop"
$rootDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = $rootDir
$py = Join-Path $rootDir "third_party\fdbja-venv\Scripts\python.exe"
$fdbja = Join-Path $rootDir "third_party\fdbja-venv\Scripts\fdbja.exe"

if (-not (Test-Path $fdbja)) {
    throw "fdbja venv not found at $fdbja. Run: uv venv third_party/fdbja-venv --python 3.12 && uv pip install --python third_party/fdbja-venv/Scripts/python.exe fdbja websockets scipy sherpa-onnx huggingface_hub 'reazonspeech-k2-asr @ git+https://github.com/reazon-research/ReazonSpeech.git#subdirectory=pkg/k2-asr'"
}

if ($Overwrite) {
    Remove-Item -Recurse -Force (Join-Path $rootDir "eval_outputs\fdbja\eval\pause_duplexkit_output") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $rootDir "eval_outputs\fdbja\eval\smooth_tt_duplexkit_output") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $rootDir "eval_outputs\fdbja\eval\pause_duplexkit_asr") -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force (Join-Path $rootDir "eval_outputs\fdbja\eval\smooth_tt_duplexkit_asr") -ErrorAction SilentlyContinue
}

Write-Host "=== [1/4] fdbja infer ===" -ForegroundColor Cyan
$inferArgs = @("infer", "--config", $Config)
if ($Limit -gt 0) { $inferArgs += @("--limit", "$Limit") }
& $fdbja @inferArgs
if ($LASTEXITCODE -ne 0) { throw "fdbja infer failed" }

Write-Host "=== [2/4] VAD-segmented ReazonSpeech k2 transcribe ===" -ForegroundColor Cyan
& $py (Join-Path $rootDir "benchmarks\fdbja\transcribe_segmented.py") --config $Config
if ($LASTEXITCODE -ne 0) { throw "transcribe_segmented failed" }

Write-Host "=== [3/4] fdbja score-offline & leaderboard ===" -ForegroundColor Cyan
& $fdbja score-offline --config $Config
if ($LASTEXITCODE -ne 0) { throw "score-offline failed" }
& $fdbja leaderboard --results (Join-Path $rootDir "eval_outputs\fdbja\results\summary.json")

Write-Host "=== [4/4] fdbja analyze-profile ===" -ForegroundColor Cyan
& $fdbja analyze-profile --results (Join-Path $rootDir "eval_outputs\fdbja\results\results.json") --out (Join-Path $rootDir "eval_outputs\fdbja\results\profile")
Get-Content (Join-Path $rootDir "eval_outputs\fdbja\results\profile\profile.md")
